// One requantiser lane: v = sat((acc * mul + 2^(15+s)) >> (16+s)), one DSP48E1 (25 x 18 multiplier and post-adder).
// Hidden layers index the SiLU table with an 11-bit v; output layers return v itself (10 or 8 bits).
// Nine clocks from acc to y.
module y8_requant (
    input  wire               clk,
    input  wire signed [24:0] sum, bias,
    input  wire [15:0]        mul,
    input  wire [3:0]         s,
    input  wire               hidden, wide,   // table output; 10-bit (wide) or 8-bit logits
    // table load: two 32-bit words per beat
    input  wire               twe,
    input  wire [8:0]         twa,
    input  wire [31:0]        twd,
    output reg signed [9:0]   y
);
    reg signed [24:0] acc, a1;
    reg [15:0]        m0;
    reg signed [16:0] b1;
    reg [3:0]         s0, s1, s2, s3, s4;
    reg signed [41:0] m;                 // exactly the bits of a 25 x 17 bit product: Yosys 0.33 loses a repeated sign bit
    reg signed [47:0] c, p;
    reg signed [31:0] v1, v2;
    reg signed [10:0] v;
    wire [47:0] one = 48'd1;
    always @(posedge clk) begin
        acc <= sum + bias;               m0 <= mul;            s0 <= s;
        a1  <= acc;                      b1 <= {1'b0, m0};     s1 <= s0;
        m   <= a1 * b1;                  c  <= one << (5'd15 + s1);  s2 <= s1;
        p   <= m + c;                                          s3 <= s2;
        case (s3[3:2])
            2'd0: v1 <= p[47:16];
            2'd1: v1 <= {{4{p[47]}}, p[47:20]};
            2'd2: v1 <= {{8{p[47]}}, p[47:24]};
            2'd3: v1 <= {{12{p[47]}}, p[47:28]};
        endcase
        s4 <= s3;
        case (s4[1:0])
            2'd0: v2 <= v1;
            2'd1: v2 <= v1 >>> 1;
            2'd2: v2 <= v1 >>> 2;
            2'd3: v2 <= v1 >>> 3;
        endcase
        if (hidden)    v <= (&v2[31:10] | ~|v2[31:10]) ? v2[10:0] : {v2[31], {10{~v2[31]}}};
        else if (wide) v <= (&v2[31:9] | ~|v2[31:9]) ? v2[10:0] : {{2{v2[31]}}, {9{~v2[31]}}};
        else           v <= (&v2[31:7] | ~|v2[31:7]) ? v2[10:0] : {{4{v2[31]}}, {7{~v2[31]}}};
    end
    (* ram_style = "block" *) reg [31:0] mem [0:511];
    reg [31:0] q;
    reg signed [10:0] vd;
    wire [10:0] idx = {~v[10], v[9:0]};     // v + 1024
    always @(posedge clk) begin
        if (twe) mem[twa] <= twd;
        q  <= mem[idx[10:2]];
        vd <= v;
        if (hidden)
            case (vd[1:0])
                2'd0: y <= {2'b0, q[7:0]};
                2'd1: y <= {2'b0, q[15:8]};
                2'd2: y <= {2'b0, q[23:16]};
                2'd3: y <= {2'b0, q[31:24]};
            endcase
        else y <= vd[9:0];
    end
endmodule
