// The MAC array without DSP slices: 72 products of W-bit signed weights and A-bit unsigned activations per output channel,
// in LUTs, with the same adder-tree depth. For the branch whose weights tolerate few bits. sum follows x and w by six clocks.
module y8_mac_lut #(parameter NO = 1, W = 4, A = 8) (
    input  wire                 clk,
    input  wire [72*A-1:0]      x,
    input  wire [NO*72*W-1:0]   w,
    output wire [NO*25-1:0]     sum
);
    localparam P = W + A;
    genvar o, j;
    generate
        for (o = 0; o < NO; o = o + 1) begin : out
            wire [72*P-1:0] pr;
            for (j = 0; j < 72; j = j + 1) begin : mul
                (* use_dsp = "no" *) reg signed [P-1:0] m;
                reg signed [W-1:0] wr;
                reg signed [A:0]   xr;
                always @(posedge clk) begin
                    wr <= w[(o*72+j)*W +: W];
                    xr <= {1'b0, x[j*A +: A]};
                    m  <= wr * xr;
                end
                assign pr[j*P +: P] = m;
            end
            wire signed [24:0] s0, s1;
            reg  signed [24:0] s;
            y8_tree36 #(P) t0 (.clk(clk), .a(pr[36*P-1:0]),    .c(36'b0), .s(s0));
            y8_tree36 #(P) t1 (.clk(clk), .a(pr[72*P-1:36*P]), .c(36'b0), .s(s1));
            always @(posedge clk) s <= s0 + s1;
            assign sum[o*25 +: 25] = s;
        end
    endgenerate
endmodule
