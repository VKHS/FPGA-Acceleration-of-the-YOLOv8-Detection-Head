// Two DMA channels between the memory and the accelerator's streams. The registers are those of AMD's AXI DMA in direct
// register mode (PG021), so the driver does not care which of the two is in the bitstream:
//
//            memory to stream   stream to memory
//   control        00h                30h          bit 0 run, bit 2 reset
//   status         04h                34h          bit 0 halted, bit 1 idle, bits 4, 5, 6 errors
//   address        18h                48h          bytes, multiple of 8
//   length         28h                58h          bytes; writing it starts the transfer. After the end the second
//                                                  channel shows how many bytes have come.
//
// The address registers and the first length can only be written. Registers beyond that map: 60h identification
// "Y8HD", 64h clocks since the start, 68h clocks in which the accelerator had a layer in work (a write clears it),
// 6Ch state, 70h bytes that the first channel still has to hand over, 7Ch version, 80h a spare register for tests.
//
// Two-dimensional transfers: 74h (first channel) and 78h (second channel) give the shape of the next transfer, words
// per run [11:0] and words to skip after every run [27:16]. This is how a layer reads or writes a range of channels
// inside a wider map. The start of the transfer uses the shape up, so a transfer without one is contiguous. The
// length counts the words that are moved, not the skipped ones.
//
// Bursts have at most 16 words of 64 bits and never cross a multiple of 128 bytes. The reset bit of either channel
// clears both channels and the accelerator, as soon as the memory system has answered every request. The clearing
// lasts 24 clocks, because it reaches the register slices and the accelerator one and two clocks later than the
// channels: a single clock would let a word of the accelerator slip into a slice that is already empty.
module y8_dma #(parameter LW = 23) (
    input  wire        clk, rst,
    input  wire        we,
    input  wire [7:2]  wa,
    input  wire [31:0] wd,
    input  wire [7:2]  ra,
    output reg  [31:0] rd,
    // AXI3 read channel
    output reg  [31:0] araddr, output reg [3:0] arlen, output reg arvalid, input wire arready,
    input  wire [63:0] rdata, input wire [1:0] rresp, input wire rvalid, output reg rready,
    // AXI3 write channel
    output reg  [31:0] awaddr, output reg [3:0] awlen, output reg awvalid, input wire awready,
    output reg  [63:0] wdata, output reg wlast, output reg wvalid, input wire wready,
    input  wire [1:0]  bresp, input wire bvalid, output reg bready,
    // to the accelerator
    output wire [63:0] m_tdata, output wire m_tvalid, input wire m_tready,
    // from the accelerator
    input  wire [63:0] s_tdata, input wire s_tlast, input wire s_tvalid, output wire s_tready,
    output wire        core_rst,
    input  wire [3:0]  core_state,
    output wire [1:0]  busy,
    output wire        error
);
    localparam CR0 = 0, SR0 = 1, SA = 6, LEN0 = 10, CR1 = 12, SR1 = 13, DA = 18, LEN1 = 22, ID = 24, CLOCKS = 25, WORK = 26, STATE = 27, GIVE = 28,
               SHAPE0 = 29, SHAPE1 = 30, VERSION = 31, SPARE = 32;
    reg clear, ask_reset;
    function [4:0] upto16(input [11:0] v); upto16 = v[11:4] != 0 ? 5'd16 : {1'b0, v[3:0]}; endfunction
    function [4:0] least(input [4:0] a, input [4:0] b); least = a < b ? a : b; endfunction

    // ---------------------------------------------------------------- memory to stream
    reg         run0, idle0, act0;
    reg  [2:0]  err0;                           // decode, slave, internal
    reg  [31:0] sa;
    reg  [28:0] a0;                             // address of the next burst, in words
    reg  [LW-4:0] ask, give;                    // words still to request, words still to hand over
    reg  [6:0]  room;                           // FIFO places that no request has claimed
    reg  [6:0]  flying;                         // words that are under way
    reg  [4:0]  n0;
    reg  [11:0] run_n0, skip_n0, run_0, skip_0; // shape of the next transfer, and of the one at work
    reg  [11:0] left0;                          // words still to request in this run
    reg  [4:0]  most_run0, most_ask0, lim0;     // longest burst that the run and the length allow, 0 at the end
    reg         flat_n0, flat0, turn0;          // contiguous; the burst ends a run
    reg  [12:0] hop0;                           // from one burst to the next
    reg  [2:0]  s0;
    reg         rv;
    reg  [1:0]  rr;
    reg  [63:0] rw;
    wire [6:0]  level0;
    wire        pop0 = m_tvalid && m_tready;
    y8_fifo #(64, 6) u_f0 (.clk(clk), .rst(rst || clear), .we(rv), .wd(rw), .re(pop0), .rd(m_tdata), .valid(m_tvalid), .level(level0));
    wire [4:0]  to_edge0 = 5'd16 - a0[3:0];
    reg         claim;
    always @(posedge clk) begin
        rready <= 1;                            // a request is made only when the FIFO has room for the answer
        rv <= rvalid && rready;
        rw <= rdata;
        rr <= rresp;
        claim <= 0;
        room   <= room + pop0 - (claim ? n0 : 5'd0);
        flying <= flying - rv + (claim ? n0 : 5'd0);
        case (s0)
            0: if (act0 && lim0 != 0 && run0 && !ask_reset) begin
                n0 <= least(lim0, to_edge0);
                s0 <= 1;
            end
            1: begin
                turn0 <= !flat0 && left0 == n0;
                hop0  <= n0 + (!flat0 && left0 == n0 ? skip_0 : 12'd0);
                if (ask_reset) s0 <= 0;
                else if (room >= 16) begin
                    araddr  <= {a0, 3'b0};
                    arlen   <= n0 - 1'b1;
                    arvalid <= 1;
                    claim   <= 1;
                    s0      <= 2;
                end
            end
            2: if (arready) begin
                arvalid <= 0;
                a0    <= a0 + hop0;
                ask   <= ask - n0;
                left0 <= turn0 ? run_0 : left0 - n0;
                s0    <= 3;
            end
            3: begin                            // also the first state of a transfer
                most_run0 <= flat0 ? 5'd16 : upto16(left0);
                most_ask0 <= ask[LW-4:4] != 0 ? 5'd16 : {1'b0, ask[3:0]};
                s0        <= 4;
            end
            default: begin
                lim0 <= least(most_run0, most_ask0);
                s0   <= 0;
            end
        endcase
        if (pop0) give <= give - 1'b1;
        if (act0 && give == 0) begin act0 <= 0; idle0 <= 1; end
        if (rv && rr[1]) begin err0 <= rr[0] ? 3'b100 : 3'b010; end
        if (we && wa == CR0) run0 <= wd[0];
        if (we && wa == SA) sa <= wd;
        if (we && wa == SHAPE0) begin run_n0 <= wd[11:0]; skip_n0 <= wd[27:16]; flat_n0 <= wd[11:0] == 0; end
        if (we && wa == LEN0 && run0 && !act0 && wd[LW-1:3] != 0) begin
            a0 <= sa[31:3]; ask <= wd[LW-1:3]; give <= wd[LW-1:3]; act0 <= 1; idle0 <= 0;
            run_0 <= run_n0; skip_0 <= skip_n0; left0 <= run_n0; flat0 <= flat_n0; flat_n0 <= 1; s0 <= 3;
        end
        if (rst || clear) begin
            flying <= 0; run0 <= 0; idle0 <= 0; act0 <= 0; err0 <= 0; s0 <= 0; arvalid <= 0; room <= 64; claim <= 0; rv <= 0; ask <= 0; give <= 0; lim0 <= 0; flat_n0 <= 1;
        end
        if (rst) rready <= 0;
    end

    // ---------------------------------------------------------------- stream to memory
    reg         run1, idle1, act1, ended;
    reg  [2:0]  err1;
    reg  [31:0] da;
    reg  [28:0] a1;
    reg  [LW-4:0] free, moved;                  // words that still fit into the buffer, words written
    reg  [4:0]  n1, left;
    reg  [2:0]  s1;
    reg         much;                           // more than any burst fits into the buffer
    reg  [11:0] run_n1, skip_n1, run_1, skip_1, left1;
    reg  [4:0]  most_run1, edge1, need;         // words that make a full burst at this address
    reg         flat_n1, flat1, turn1;
    reg  [12:0] hop1;
    reg  [3:0]  open;                           // bursts without response
    reg         bv;
    reg  [1:0]  br;
    wire [6:0]  level1;
    wire [63:0] fw;
    wire        fv;
    reg         accept;
    assign s_tready = accept;
    wire        push1 = s_tvalid && accept;
    wire        load  = s1 == 2 && left != 0 && (!wvalid || wready);
    y8_fifo #(64, 6) u_f1 (.clk(clk), .rst(rst || clear), .we(push1), .wd(s_tdata), .re(load), .rd(fw), .valid(fv), .level(level1));
    always @(posedge clk) begin
        accept <= act1 && !ended && !(push1 && s_tlast) && level1 < 60;
        bready <= 1;
        bv <= bvalid && bready;
        br <= bresp;
        if (push1 && s_tlast) ended <= 1;
        case (s1)
            0: begin                            // a full burst, or the rest after the last word of the packet
                n1 <= level1 < need ? level1[4:0] : need;
                if (act1 && run1 && !ask_reset && (level1 >= need || (ended && level1 != 0))) s1 <= 1;
            end
            1: if (!awvalid) begin
                turn1 <= !flat1 && left1 == n1;
                hop1  <= n1 + (!flat1 && left1 == n1 ? skip_1 : 12'd0);
                if (!much && free[3:0] < n1) err1[0] <= 1;      // the packet is longer than the buffer
                else begin
                    awaddr  <= {a1, 3'b0};
                    awlen   <= n1 - 1'b1;
                    awvalid <= 1;
                end
            end else if (awready) begin
                awvalid <= 0;
                left    <= n1;
                s1      <= 2;
            end
            2: if (left == 0 && (!wvalid || wready)) begin
                a1    <= a1 + hop1;
                free  <= free - n1;
                moved <= moved + n1;
                left1 <= turn1 ? run_1 : left1 - n1;
                s1    <= 3;
            end
            3: begin                            // also the first state of a transfer
                most_run1 <= flat1 ? 5'd16 : upto16(left1);
                edge1     <= 5'd16 - a1[3:0];
                much      <= free[LW-4:4] != 0;
                s1        <= 4;
            end
            default: begin
                need <= least(most_run1, edge1);
                s1   <= 0;
            end
        endcase
        if (load) begin
            wdata  <= fw;
            wlast  <= left == 1;
            wvalid <= 1;
            left   <= left - 1'b1;
        end else if (wready) wvalid <= 0;
        open <= open + (s1 == 1 && awvalid && awready) - bv;
        if (bv && br[1]) err1[2:1] <= br[0] ? 2'b10 : 2'b01;
        if (act1 && ended && level1 == 0 && s1 == 0 && open == 0 && !bv) begin act1 <= 0; idle1 <= 1; ended <= 0; end
        if (we && wa == CR1) run1 <= wd[0];
        if (we && wa == DA) da <= wd;
        if (we && wa == SHAPE1) begin run_n1 <= wd[11:0]; skip_n1 <= wd[27:16]; flat_n1 <= wd[11:0] == 0; end
        if (we && wa == LEN1 && run1 && !act1 && wd[LW-1:3] != 0) begin
            a1 <= da[31:3]; free <= wd[LW-1:3]; moved <= 0; act1 <= 1; idle1 <= 0; ended <= 0;
            run_1 <= run_n1; skip_1 <= skip_n1; left1 <= run_n1; flat1 <= flat_n1; flat_n1 <= 1; s1 <= 3;
        end
        if (rst || clear) begin
            run1 <= 0; idle1 <= 0; act1 <= 0; ended <= 0; err1 <= 0; s1 <= 0; awvalid <= 0; wvalid <= 0; open <= 0; accept <= 0; left <= 0; flat_n1 <= 1;
        end
        if (rst) bready <= 0;
    end

    // ---------------------------------------------------------------- registers
    reg [31:0] clocks, work, counts, wide, spare;
    reg [6:0]  flags;
    reg [5:0]  quiet;                           // clocks without traffic after a request to reset
    assign core_rst = clear;
    assign busy  = {act1, act0};
    assign error = err0 != 0 || err1 != 0;
    always @(posedge clk) begin
        clear <= quiet[5] && quiet[4:3] != 2'b11;
        if (we && (wa == CR0 || wa == CR1) && wd[2]) ask_reset <= 1;
        if (!ask_reset || arvalid || awvalid || wvalid || claim || flying != 0 || open != 0 || left != 0) quiet <= 0;
        else quiet <= quiet + 1'b1;
        if (&quiet) ask_reset <= 0;
        clocks <= clocks + 1'b1;
        if (core_state != 0) work <= work + 1'b1;
        if (we && wa == WORK) work <= 0;
        if (we && wa == SPARE) spare <= wd;
        if (rst) begin clocks <= 0; work <= 0; ask_reset <= 0; quiet <= 0; clear <= 0; end
        // a read answers two clocks after its address: three selections, then their union
        flags  <= 0;
        counts <= 0;
        wide   <= 0;
        case (ra)
            CR0: flags <= {4'b0, ask_reset, 1'b1, run0};
            SR0: flags <= {err0, 2'b0, idle0, !run0};
            CR1: flags <= {4'b0, ask_reset, 1'b1, run1};
            SR1: flags <= {err1, 2'b0, idle1, !run1};
            VERSION: flags <= 7'd2;
        endcase
        case (ra)
            CLOCKS: counts <= clocks;
            WORK:   counts <= work;
            SPARE:  counts <= spare;
        endcase
        case (ra)
            LEN1:  wide <= {moved, 3'b0};
            GIVE:  wide <= {give, 3'b0};
            ID:    wide <= 32'h59384844;
            STATE: wide <= {9'b0, level1, 1'b0, level0, 2'b0, act1, act0, core_state};
        endcase
        rd <= flags | counts | wide;
    end
endmodule
