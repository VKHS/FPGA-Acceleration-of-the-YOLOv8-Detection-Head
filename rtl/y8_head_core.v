// The feature-to-box accelerator: one 64-bit stream in, one 64-bit stream out, one packet per layer.
// Packet format and record layout: y8head/program.py. The HLS C++ twin is hls/src/head.cpp.
//
//   issue clock t    controller sends window addresses, weight address, flags
//   t+5              window x, weights of the even channels (odd ones at t+6)
//   t+13             sum of the 72 products of every output channel
//   t+14             accumulator; a finished group enters the requantisers
//   t+23             table outputs or logits reach the sink
module y8_head_core #(
    parameter NO  = 4,           // output channels per clock (2, 4 or 8)
    parameter WAW = 10,          // weight memory: 2^WAW addresses
    parameter LAW = 9,           // line buffer bank: 2^LAW words
    parameter DECODE = 1         // class filter, marks and box decoder (NO = 4)
) (
    input  wire        clk,
    input  wire        rst,
    input  wire [63:0] s_tdata,
    input  wire        s_tvalid,
    output wire        s_tready,
    output wire [63:0] m_tdata,
    output wire        m_tvalid,
    output wire        m_tlast,
    input  wire        m_tready,
    output wire [3:0]  o_state
);
    localparam LNO = NO == 8 ? 3 : NO == 4 ? 2 : 1;
    localparam CFG0 = 0, CFG1 = 1, PARAM = 2, TABLE = 3, WEIGHT = 4, PREP = 5, RUN = 6, DRAIN = 7, TAIL = 8, MARK = 9;
    localparam FEATURE = 0, CLASS = 1, BOX = 2;

    // ---------------------------------------------------------------- configuration
    reg [3:0]  st;
    reg [9:0]  W, H;
    reg [6:0]  CI, CO;
    reg        k1, s2, compact, lut;
    reg [1:0]  snk, gate, scale;
    reg [7:0]  zx;
    reg signed [15:0] thr;
    reg [10:0] wn;
    reg [8:0]  c2;
    reg [10:0] cnt;
    reg [6:0]  beat;
    reg        half, wr;
    reg [WAW-1:0] wwa;
    reg [5:0]  wait_cnt;
    assign o_state = st;

    wire run = st == RUN;
    wire l_ready;
    assign s_tready = st == CFG0 || st == CFG1 || st == PARAM || st == WEIGHT || (st == TABLE && half) || (run && l_ready);
    wire take = s_tvalid && s_tready;

    // ---------------------------------------------------------------- loader: pixels into the line buffer
    reg [9:0]  lx, ly;
    reg [6:0]  lj;
    reg [1:0]  lr, lc, lsr, lsc;
    reg [LAW-1:0] lb0;
    reg [2:0]  lstep;
    reg [3:0]  lq;
    reg        q_done, lj_end;           // lj_end: lj == CI - 1
    reg [6:0]  cim2;
    reg signed [14:0] gain, gain_m1;     // pixels that the controller released one clock ago, and that minus 1
    reg signed [14:0] free;      // pixels that may still be written before they would overwrite the window, minus 1
    reg signed [14:0] slack;     // pixels present beyond the first one that the centre pixel needs
    wire q_bit, p_bit;
    reg  p_done;
    wire absent = compact && !q_bit;
    wire space  = !q_done && (!free[14] || p_done);
    assign l_ready = space && !absent;
    wire l_take = run && l_ready && s_tvalid;
    wire q_adv  = run && space && (absent || (s_tvalid && lj_end));
    wire q_eol  = lx == W - 1'b1;
    reg [11:0] lwe;
    reg [LAW-1:0] lwa;
    reg [63:0] lwd;
    always @(posedge clk) begin
        lwe <= l_take ? 12'b1 << (k1 ? 3 * lsr + lsc : 3 * lr + lc) : 12'b0;
        lwa <= k1 ? {lq, lstep} : lb0 + lj;
        lwd <= s_tdata;
    end

    // ---------------------------------------------------------------- controller of the MAC array
    reg [9:0]  cx, cy;
    reg [1:0]  cr, cc;
    reg [LAW-1:0] cb0, cbm, cbp; // base of the centre column's bank words, one column group before and after
    reg [6:0]  co, ci, sm1, sm2, com2;   // steps per group - 1 and - 2, groups - 2
    reg        ci_end, co_end;           // registered: ci == sm1, co == CO - 1
    reg [WAW-1:0] wa;
    reg [3:0]  pq;
    reg        credit;
    wire ready  = !slack[14] || q_done;
    wire p_act  = (gate == 0 || p_bit) && !(s2 && (cx[0] | cy[0]));
    wire issue  = run && !p_done && p_act && ready && credit;
    wire p_adv  = run && !p_done && (!p_act || (issue && ci_end && co_end));
    wire p_eol  = cx == W - 1'b1, p_eof = cy == H - 1'b1;
    wire x0 = cx == 0, y0 = cy == 0;
    wire [8:0] off = k1 ? 9'b0 : {{3{p_eof}}, 3'b0, {3{y0}}} | {3{p_eol, 1'b0, x0}};
    wire [LAW-1:0] a0 = k1 ? {pq, ci[2:0]} : (cc == 2 ? cbp : cb0) + ci;
    wire [LAW-1:0] a1 = k1 ? {pq, ci[2:0]} : cb0 + ci;
    wire [LAW-1:0] a2 = k1 ? {pq, ci[2:0]} : (cc == 0 ? cbm : cb0) + ci;

    always @(posedge clk) begin       // settles while the weights are loaded
        sm1  <= !k1 ? CI - 1'b1 : CI <= 9 ? 0 : CI <= 18 ? 1 : CI <= 27 ? 2 : CI <= 36 ? 3 : CI <= 45 ? 4 : CI <= 54 ? 5 : CI <= 63 ? 6 : 7;
        sm2  <= sm1 - 1'b1;
        com2 <= CO - 2'd2;
        cim2 <= CI - 2'd2;
    end
    always @(posedge clk) begin
        if (st == PREP) begin
            lx <= 0; ly <= 0; lj <= 0; lr <= 0; lc <= 0; lsr <= 0; lsc <= 0; lb0 <= 0; lstep <= 0; lq <= 0; q_done <= 0;
            cx <= 0; cy <= 0; cr <= 0; cc <= 0; cb0 <= 0; cbm <= 0 - CI; cbp <= CI; co <= 0; ci <= 0; wa <= 0; pq <= 0;
            p_done <= 0;
            lj_end <= CI == 1; gain <= 0; gain_m1 <= -15'sd1;
            free  <= k1 ? 15'd15 : {4'b0, W, 1'b0} + W - 1'b1;
            slack <= k1 ? -15'sd1 : -$signed({5'b0, W}) - 15'sd2;
            ci_end <= sm1 == 0;
            co_end <= CO == 1;
        end else begin
            gain    <= !p_adv ? 15'sd0 : k1 ? 15'sd1 : p_eol ? $signed({5'b0, W}) : 15'sd0;
            gain_m1 <= !p_adv ? -15'sd1 : k1 ? 15'sd0 : p_eol ? $signed({5'b0, W}) - 15'sd1 : -15'sd1;
            free    <= free + (q_adv ? gain_m1 : gain);
            slack   <= slack + $signed({{14{p_adv && !q_adv}}, p_adv ^ q_adv});
            if (l_take && !q_adv) begin
                lj <= lj + 1'b1;
                lj_end <= lj == cim2;
                if (lsc == 2) begin
                    lsc <= 0;
                    if (lsr == 2) begin lsr <= 0; lstep <= lstep + 1'b1; end else lsr <= lsr + 1'b1;
                end else lsc <= lsc + 1'b1;
            end
            if (q_adv) begin
                lj <= 0; lj_end <= CI == 1; lsr <= 0; lsc <= 0; lstep <= 0; lq <= lq + 1'b1;
                if (q_eol) begin
                    lx <= 0; lc <= 0; lb0 <= 0; lr <= lr + 1'b1; ly <= ly + 1'b1;
                    if (ly == H - 1'b1) q_done <= 1;
                end else begin
                    lx <= lx + 1'b1;
                    if (lc == 2) begin lc <= 0; lb0 <= lb0 + CI; end else lc <= lc + 1'b1;
                end
            end
            if (issue) begin
                wa <= ci_end && co_end ? 0 : wa + 1'b1;
                ci <= ci_end ? 0 : ci + 1'b1;
                ci_end <= ci_end ? sm1 == 0 : ci == sm2;
                if (ci_end) begin
                    co <= co_end ? 0 : co + 1'b1;
                    co_end <= co_end ? CO == 1 : co == com2;
                end
            end
            if (p_adv) begin
                pq <= pq + 1'b1;
                if (p_eol) begin
                    cx <= 0; cc <= 0; cb0 <= 0; cbm <= 0 - CI; cbp <= CI; cy <= cy + 1'b1; cr <= cr + 1'b1;
                    if (p_eof) p_done <= 1;
                end else begin
                    cx <= cx + 1'b1;
                    if (cc == 2) begin cc <= 0; cbm <= cb0; cb0 <= cbp; cbp <= cbp + CI; end else cc <= cc + 1'b1;
                end
            end
        end
    end

    // ---------------------------------------------------------------- window, weights, products
    wire [575:0] x;
    reg  [575:0] x_d;
    wire [575:0] xs;
    wire [NO*576-1:0] w;
    wire [NO*25-1:0]  sum;
    y8_linebuf #(LAW) u_lb (.clk(clk), .we(lwe), .waddr(lwa), .wdata(lwd), .raddr({a2, a1, a0}), .k1(k1), .cr(cr), .cc(cc),
                            .off(off), .zx(zx), .x(x));
    y8_weights #(NO, WAW) u_w (.clk(clk), .beat(st == WEIGHT && take), .beat_no(beat), .d(s_tdata), .wr(wr), .wa(wwa), .ra(wa), .w(w));
    always @(posedge clk) x_d <= x;
    genvar g;
    generate
        for (g = 0; g < 72; g = g + 1) begin : skew
            assign xs[g*8 +: 8] = g % 2 ? x_d[g*8 +: 8] : x[g*8 +: 8];
        end
    endgenerate
    y8_mac_array #(NO) u_mac (.clk(clk), .x(xs), .w(w), .sum(sum));

    // ---------------------------------------------------------------- control that travels with the data
    reg [12:0] v_issue, v_first;             // t+1 .. t+13
    reg [22:0] v_group, v_last;              // t+1 .. t+23
    reg [6:0]  co_p [1:23];
    reg [6:0]  cx_p [1:23], cy_p [1:23];
    integer i;
    always @(posedge clk) begin
        v_issue <= {v_issue[11:0], issue};
        v_first <= {v_first[11:0], ci == 0};
        v_group <= {v_group[21:0], issue && ci_end};
        v_last  <= {v_last[21:0], co_end};
        co_p[1] <= co;  cx_p[1] <= cx[6:0];  cy_p[1] <= cy[6:0];
        for (i = 2; i <= 23; i = i + 1) begin
            co_p[i] <= co_p[i-1];  cx_p[i] <= cx_p[i-1];  cy_p[i] <= cy_p[i-1];
        end
        if (rst) begin v_issue <= 0; v_group <= 0; end
    end

    // ---------------------------------------------------------------- accumulators, requantisers, tables
    wire [NO*10-1:0] y;
    reg  [NO-1:0] pwe;                        // parameters and tables: the load side is registered once
    reg  [5:0]    pwa;
    reg  [44:0]   pwd;
    reg           twe;
    reg  [8:0]    twa;
    reg  [31:0]   twd;
    always @(posedge clk) begin
        for (i = 0; i < NO; i = i + 1) pwe[i] <= st == PARAM && take && cnt[LNO-1:0] == i;
        pwa <= cnt[LNO+5:LNO];
        pwd <= {s_tdata[51:48], s_tdata[47:32], s_tdata[24:0]};
        twe <= st == TABLE && s_tvalid;
        twa <= {cnt[7:0], half};
        twd <= half ? s_tdata[63:32] : s_tdata[31:0];
    end
    generate
        for (g = 0; g < NO; g = g + 1) begin : lane
            reg signed [24:0] acc;
            wire signed [24:0] s_in = sum[g*25 +: 25];
            always @(posedge clk) if (v_issue[12]) acc <= v_first[12] ? s_in : acc + s_in;
            (* ram_style = "distributed" *) reg [44:0] prm [0:63];
            reg [44:0] pr;
            always @(posedge clk) begin
                if (pwe[g]) prm[pwa] <= pwd;
                pr <= prm[co_p[13][5:0]];
            end
            y8_requant u (.clk(clk), .sum(acc), .bias(pr[24:0]), .mul(pr[40:25]), .s(pr[44:41]), .hidden(lut), .wide(snk == BOX),
                          .twe(twe), .twa(twa), .twd(twd),
                          .y(y[g*10 +: 10]));
        end
    endgenerate
    wire y_valid = v_group[22], y_last = v_last[22];
    wire [6:0] y_co = co_p[23];

    // ---------------------------------------------------------------- sinks
    reg  [63:0] pack, hold;
    reg  [1:0]  fill;
    reg         have;
    wire [NO*8-1:0] bytes;
    generate
        for (g = 0; g < NO; g = g + 1) begin : byt
            assign bytes[g*8 +: 8] = y[g*10 +: 8];
        end
    endgenerate
    wire [63:0] packed_now = (fill == 0 ? 64'b0 : pack) | ({{(64-NO*8){1'b0}}, bytes} << (fill * NO * 8));
    wire        word_done  = y_valid && snk == FEATURE && (fill == 8 / NO - 1 || y_last);
    wire        box_valid;
    wire [63:0] box_data;
    wire [10:0] box_count, cls_count;
    wire        cls_over, marks_busy;
    reg         mark_go;

    reg         fw;
    reg  [64:0] fd;
    always @(posedge clk) begin
        fw <= 0;
        fd <= 65'bx;
        if (st == CFG0) begin fill <= 0; have <= 0; end
        if (y_valid && snk == FEATURE) begin
            pack <= packed_now;
            fill <= word_done ? 0 : fill + 1'b1;
            if (word_done) begin
                hold <= packed_now;
                have <= 1;
                fw   <= have;
                fd   <= {1'b0, hold};
            end
        end
        if (box_valid) begin fw <= 1; fd <= {1'b0, box_data}; end
        if (st == TAIL) begin
            fw <= 1;
            fd <= snk == FEATURE ? {1'b1, hold} : snk == CLASS ? {1'b1, 4'hC, 43'b0, cls_over, 5'b0, cls_count}
                                                               : {1'b1, 4'hC, 43'b0, cls_over, 5'b0, box_count};
        end
        if (rst) fw <= 0;
    end

    generate
        if (DECODE) begin : decode
            wire [9:0]  ra_m, ra_b;
            wire [28:0] rd;
            y8_class_filter u_cls (.clk(clk), .clear(rst || (st == PREP && snk == CLASS)), .en(snk == CLASS), .valid(y_valid),
                .first(y_co == 0), .last(y_last), .co(y_co[4:0]), .v0(y[7:0]), .v1(y[17:10]), .v2(y[27:20]), .v3(y[37:30]),
                .x(cx_p[23]), .y(cy_p[23]), .thr(thr), .count(cls_count), .overflow(cls_over), .ra(snk == BOX ? ra_b : ra_m), .rd(rd));
            y8_marks u_marks (.clk(clk), .rst(rst), .start(mark_go), .count(cls_count), .ra(ra_m), .rd(rd), .busy(marks_busy),
                .p_load(st == PREP || (p_adv && p_eol)), .p_step(p_adv), .p_plane(gate == 2), .p_row(st == PREP ? 7'd0 : cy[6:0] + 7'd1), .p_bit(p_bit),
                .q_load(st == PREP || (q_adv && q_eol)), .q_step(q_adv), .q_plane(!k1), .q_row(st == PREP ? 7'd0 : ly[6:0] + 7'd1), .q_bit(q_bit));
            y8_box_decoder u_box (.clk(clk), .rst(rst), .clear(st == PREP), .valid(y_valid && snk == BOX), .co(y_co[3:0]),
                .v0(y[9:0]), .v1(y[19:10]), .v2(y[29:20]), .v3(y[39:30]), .scale(scale), .ra(ra_b), .rd(rd),
                .ovalid(box_valid), .odata(box_data), .count(box_count));
        end else begin : plain
            assign {p_bit, q_bit, box_valid, cls_over, marks_busy} = 5'b11000;
            assign box_data = 0;
            assign box_count = 0;
            assign cls_count = 0;
        end
    endgenerate

    // ---------------------------------------------------------------- output FIFO; the controller keeps room for what is in flight
    wire [6:0] level;
    y8_fifo #(65, 6) u_fifo (.clk(clk), .rst(rst), .we(fw), .wd(fd), .re(m_tvalid && m_tready), .rd({m_tlast, m_tdata}), .valid(m_tvalid), .level(level));
    always @(posedge clk) credit <= level < 36;

    // ---------------------------------------------------------------- sequence of one layer
    always @(posedge clk) begin
        wr <= 0;
        mark_go <= 0;
        case (st)
            CFG0: if (take) begin
                {scale, zx, lut, compact, gate, snk, s2, k1, CO, CI, H, W} <= s_tdata[51:0];
                st <= CFG1;
            end
            CFG1: if (take) begin
                {c2, wn, thr} <= {s_tdata[40:32], s_tdata[26:16], s_tdata[15:0]};
                cnt <= 0; beat <= 0; half <= 0; wwa <= 0;
                st <= PARAM;
            end
            PARAM: if (take) begin
                cnt <= cnt + 1'b1;
                if (cnt == c2 - 1'b1) begin cnt <= 0; st <= lut ? TABLE : WEIGHT; end
            end
            TABLE: if (s_tvalid) begin
                half <= !half;
                if (half) begin
                    cnt <= cnt + 1'b1;
                    if (cnt == 255) begin cnt <= 0; st <= WEIGHT; end
                end
            end
            WEIGHT: if (take) begin
                beat <= beat == 9 * NO - 1 ? 0 : beat + 1'b1;
                if (beat == 9 * NO - 1) begin
                    wr  <= 1;
                    cnt <= cnt + 1'b1;
                    if (cnt == wn - 1'b1) st <= PREP;
                end
            end
            PREP: st <= RUN;
            RUN: begin
                wait_cnt <= 0;
                if (p_done && q_done) st <= DRAIN;
            end
            DRAIN: begin
                wait_cnt <= wait_cnt + 1'b1;
                if (&wait_cnt) st <= TAIL;
            end
            TAIL: begin
                mark_go <= snk == CLASS;
                st <= snk == CLASS ? MARK : CFG0;
            end
            MARK: if (!mark_go && !marks_busy) st <= CFG0;
            default: st <= CFG0;
        endcase
        if (wr) wwa <= wwa + 1'b1;
        if (rst) st <= CFG0;
    end
endmodule

// First-word fall-through FIFO of 2^A entries in distributed RAM.
module y8_fifo #(parameter W = 65, A = 6) (
    input  wire         clk, rst, we, re,
    input  wire [W-1:0] wd,
    output wire [W-1:0] rd,
    output wire         valid,
    output reg  [A:0]   level
);
    (* ram_style = "distributed" *) reg [W-1:0] mem [0:(1<<A)-1];
    reg [A-1:0] wp, rp;
    always @(posedge clk) begin
        if (we) begin mem[wp] <= wd; wp <= wp + 1'b1; end
        if (re) rp <= rp + 1'b1;
        level <= level + we - re;
        if (rst) begin wp <= 0; rp <= 0; level <= 0; end
    end
    assign rd = mem[rp];
    assign valid = level != 0;
endmodule
