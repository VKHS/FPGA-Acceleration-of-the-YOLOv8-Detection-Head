// Box decoder: 64 logits of one cell (four sides of 16 bins, four bins per clock) -> two 64-bit record words.
// A side is recorded while its maximum forms, then replayed against the exponential table while the next one arrives;
// N = sum(i*e_i) and D = sum(e_i) go through a pipelined restoring divider of 4 + F stages (F = 6).
module y8_box_decoder (
    input  wire              clk, rst, clear,
    input  wire              valid,
    input  wire [3:0]        co,            // group: side [3:2], bins 4*co[1:0] + lane
    input  wire signed [9:0] v0, v1, v2, v3,
    input  wire [1:0]        scale,
    output reg  [9:0]        ra,            // candidate list
    input  wire [28:0]       rd,
    output reg               ovalid,
    output reg  [63:0]       odata,
    output reg  [10:0]       count
);
    localparam F = 6;
    // ---- maximum of the four bins of a group, two clocks; the bins travel along
    reg signed [9:0] ma, mb, mc;
    reg [39:0] za, zb;
    reg        va, vb;
    reg [1:0]  ga, gb;
    always @(posedge clk) begin
        ma <= v0 > v1 ? v0 : v1;
        mb <= v2 > v3 ? v2 : v3;
        mc <= ma > mb ? ma : mb;
        za <= {v3, v2, v1, v0};
        zb <= za;
        {ga, gb} <= {co[1:0], ga};
        {va, vb} <= {valid, va};
        if (rst) {va, vb} <= 0;
    end
    // ---- record one side, then hand it over with its maximum
    reg signed [9:0] top, ptop;
    wire signed [9:0] tnew = (gb == 0 || mc > top) ? mc : top;
    reg [39:0] z0, z1, z2;
    reg [159:0] play;
    reg [2:0] left;                         // groups still to replay
    always @(posedge clk) begin
        if (vb) begin
            top <= tnew;
            case (gb)
                2'd0: z0 <= zb;
                2'd1: z1 <= zb;
                2'd2: z2 <= zb;
                default: ;
            endcase
        end
        if (vb && gb == 3) begin
            play <= {zb, z2, z1, z0};
            ptop <= tnew;
            left <= 4;
        end else if (left != 0) begin
            play <= play >> 40;
            left <= left - 1'b1;
        end
        if (rst) left <= 0;
    end
    // ---- d = max - z, saturated to the table
    reg [7:0] d0, d1, d2, d3;
    reg pv; reg [1:0] pg;
    function [7:0] gap(input signed [9:0] t, input signed [9:0] z);
        reg [10:0] q;
        begin
            q = {t[9], t} - {z[9], z};
            gap = |q[10:8] ? 8'd255 : q[7:0];
        end
    endfunction
    always @(posedge clk) begin
        d0 <= gap(ptop, play[9:0]);   d1 <= gap(ptop, play[19:10]);
        d2 <= gap(ptop, play[29:20]); d3 <= gap(ptop, play[39:30]);
        pv <= left != 0;
        pg <= 2'd0 - left[1:0];             // 4,3,2,1 -> 0,1,2,3
        if (rst) pv <= 0;
    end
    reg [11:0] rom [0:255];
    initial $readmemh("exp_table.hex", rom);
    reg [11:0] e0, e1, e2, e3;
    reg ev; reg [1:0] eg;
    reg [13:0] sd; reg [14:0] sn;
    reg sv; reg [1:0] sg;
    reg [16:0] D; reg [20:0] N;
    reg nv;
    always @(posedge clk) begin
        e0 <= rom[d0]; e1 <= rom[d1]; e2 <= rom[d2]; e3 <= rom[d3];
        ev <= pv; eg <= pg;
        sd <= e0 + e1 + e2 + e3;
        sn <= e1 + {e2, 1'b0} + {e3, 1'b0} + e3;
        sv <= ev; sg <= eg;
        if (sv) begin                       // bins 4g + lane: N += 4 g sd + sn
            D <= (sg == 0 ? 17'd0 : D) + sd;
            N <= (sg == 0 ? 21'd0 : N) + sn + (sg[0] ? {sd, 2'b0} : 16'd0) + (sg[1] ? {sd, 3'b0} : 17'd0);
        end
        nv <= sv && sg == 3;
        if (rst) begin ev <= 0; sv <= 0; nv <= 0; end
    end
    // ---- quotient of (2^(F+1) N + D) / (2 D), 4 + F bits, one bit per stage
    reg [18:0] r [0:4+F];
    reg [17:0] b [0:4+F];
    reg [3+F:0] lo [0:4+F];                 // dividend bits still to come, quotient bits already known
    reg [4+F:0] dv;
    wire [27:0] num = {N, 7'b0} + D;
    reg [18:0] t [0:3+F];
    integer i;
    always @(posedge clk) begin
        r[0]  <= num[27:4+F];
        lo[0] <= num[3+F:0];
        b[0]  <= {D, 1'b0};
        dv[0] <= nv;
        for (i = 0; i < 4 + F; i = i + 1) begin
            t[i] = {r[i][17:0], lo[i][3+F]};
            if (t[i] >= {1'b0, b[i]}) begin
                r[i+1]  <= t[i] - b[i];
                lo[i+1] <= {lo[i][2+F:0], 1'b1};
            end else begin
                r[i+1]  <= t[i];
                lo[i+1] <= {lo[i][2+F:0], 1'b0};
            end
            b[i+1]  <= b[i];
            dv[i+1] <= dv[i];
        end
        if (rst) dv <= 0;
    end
    // ---- corners
    reg [1:0] side;
    reg signed [15:0] x1, y1, x2;
    wire [9:0] q = lo[4+F];
    wire [6:0] cx = rd[6:0], cy = rd[13:7];
    wire signed [15:0] ax = {3'b0, cx, 1'b1, 5'b0}, ay = {3'b0, cy, 1'b1, 5'b0};  // (2c + 1) * 2^(F-1)
    wire signed [15:0] lm = ax - $signed({6'b0, q}), tm = ay - $signed({6'b0, q});
    wire signed [15:0] rp = ax + $signed({6'b0, q}), bp = ay + $signed({6'b0, q});
    reg [1:0] emit;
    reg [63:0] word1;
    always @(posedge clk) begin
        ovalid <= 0;
        if (dv[4+F]) begin
            side <= side + 1'b1;
            case (side)
                2'd0: x1 <= lm <<< scale;
                2'd1: y1 <= tm <<< scale;
                2'd2: x2 <= rp <<< scale;
                2'd3: begin
                    odata  <= {bp <<< scale, x2, y1, x1};
                    ovalid <= 1;
                    word1  <= {16'b0, 1'b0, cy, 1'b0, cx, 6'b0, scale, 1'b0, rd[20:14], {8{rd[28]}}, rd[28:21]};
                    emit   <= 1;
                    ra     <= ra + 1'b1;
                    count  <= count + 1'b1;
                end
            endcase
        end
        if (emit != 0) begin
            odata  <= word1;
            ovalid <= 1;
            emit   <= 0;
        end
        if (clear) begin ra <= 0; count <= 0; end
        if (rst || clear) begin side <= 0; emit <= 0; ovalid <= 0; end
    end
endmodule
