// 9 x 8 x NO multiply-accumulate array: 36 DSP pairs for every two output channels, then one adder tree per channel.
// x: byte (k*8 + i) is kernel position k, channel i. w: byte ((o*8 + i)*9 + k) is output o, channel i, position k.
// The odd channels (i = 1, 3, 5, 7) of x and w enter one clock later. sum is valid eight clocks after the even ones.
module y8_mac_array #(parameter NO = 4) (
    input  wire               clk,
    input  wire [575:0]       x,
    input  wire [NO*576-1:0]  w,
    output wire [NO*25-1:0]   sum
);
    genvar g, k, i;
    generate
        for (g = 0; g < NO / 2; g = g + 1) begin : pair
            wire [36*18-1:0] hi;
            wire [36*17-1:0] lo;
            wire [35:0]      borrow;
            for (k = 0; k < 9; k = k + 1) begin : kern
                for (i = 0; i < 4; i = i + 1) begin : chan
                    wire signed [47:0] p;
                    y8_dsp_pair u (
                        .clk(clk),
                        .w0a(w[((2*g*8 + 2*i)*9 + k)*8 +: 8]),   .w1a(w[(((2*g+1)*8 + 2*i)*9 + k)*8 +: 8]),
                        .w0b(w[((2*g*8 + 2*i+1)*9 + k)*8 +: 8]), .w1b(w[(((2*g+1)*8 + 2*i+1)*9 + k)*8 +: 8]),
                        .xa(x[(k*8 + 2*i)*8 +: 8]), .xb(x[(k*8 + 2*i+1)*8 +: 8]), .p(p));
                    assign lo[(k*4+i)*17 +: 17] = p[16:0];
                    assign hi[(k*4+i)*18 +: 18] = p[34:17];
                    assign borrow[k*4+i]        = p[16];   // a negative low field has borrowed one from the high field
                end
            end
            y8_tree36 #(17) t0 (.clk(clk), .a(lo), .c(36'b0),  .s(sum[(2*g)*25 +: 25]));
            y8_tree36 #(18) t1 (.clk(clk), .a(hi), .c(borrow), .s(sum[(2*g+1)*25 +: 25]));
        end
    endgenerate
endmodule

// Sum of 36 signed W-bit numbers and 36 single bits, three clocks.
module y8_tree36 #(parameter W = 17) (
    input  wire              clk,
    input  wire [36*W-1:0]   a,
    input  wire [35:0]       c,
    output reg signed [24:0] s
);
    reg signed [W+1:0] l1 [0:8];
    reg signed [W+3:0] l2 [0:2];
    reg [2:0] c1 [0:8];
    reg [4:0] c2 [0:2];
    integer j;
    function signed [W+1:0] ext(input [W-1:0] v);
        ext = {{2{v[W-1]}}, v};
    endfunction
    always @(posedge clk) begin
        for (j = 0; j < 9; j = j + 1) begin
            l1[j] <= (ext(a[(4*j)*W +: W]) + ext(a[(4*j+1)*W +: W])) + (ext(a[(4*j+2)*W +: W]) + ext(a[(4*j+3)*W +: W]));
            c1[j] <= {2'b0, c[4*j]} + {2'b0, c[4*j+1]} + {2'b0, c[4*j+2]} + {2'b0, c[4*j+3]};
        end
        for (j = 0; j < 3; j = j + 1) begin
            l2[j] <= l1[3*j] + l1[3*j+1] + l1[3*j+2];
            c2[j] <= {2'b0, c1[3*j]} + {2'b0, c1[3*j+1]} + {2'b0, c1[3*j+2]};
        end
        s <= l2[0] + l2[1] + l2[2] + $signed({1'b0, c2[0] + 6'd0}) + $signed({1'b0, {1'b0, c2[1]} + {1'b0, c2[2]}});
    end
endmodule
