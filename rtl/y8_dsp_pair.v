// Two cascaded DSP48E1 slices that compute four 8-bit products:
//     p = (w1a * 2^17 + w0a) * xa + (w1b * 2^17 + w0b) * xb
// The pre-adder builds w1 * 2^17 + w0 in 25 bits (|w| <= 127), the 18-bit port takes the unsigned activation, and the
// second slice adds the first through the PCOUT/PCIN cascade. Field [16:0] holds w0a*xa + w0b*xb, |.| <= 64770 < 2^16.
// The b operands enter one clock after the a operands; p follows the a operands by five clocks.
module y8_dsp_pair (
    input  wire               clk,
    input  wire signed [7:0]  w1a, w0a, w1b, w0b,
    input  wire        [7:0]  xa, xb,
    output wire signed [47:0] p
);
    reg signed [24:0] a_a, d_a, a_b, d_b, ad_a, ad_b;
    reg signed [17:0] b1_a, b2_a, b1_b, b2_b;
    reg signed [42:0] m_a, m_b;
    reg signed [47:0] p_a, p_b;
    always @(posedge clk) begin
        a_a  <= {w1a, 17'b0};
        d_a  <= {{17{w0a[7]}}, w0a};
        b1_a <= {10'b0, xa};
        ad_a <= a_a + d_a;
        b2_a <= b1_a;
        m_a  <= ad_a * b2_a;
        p_a  <= m_a;
        a_b  <= {w1b, 17'b0};
        d_b  <= {{17{w0b[7]}}, w0b};
        b1_b <= {10'b0, xb};
        ad_b <= a_b + d_b;
        b2_b <= b1_b;
        m_b  <= ad_b * b2_b;
        p_b  <= m_b + p_a;
    end
    assign p = p_b;
endmodule
