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

// Sum of 36 signed W-bit numbers and 36 single bits, three clocks. Every addition has two operands and a sign that is
// extended by hand: one carry chain each. Written as one long signed sum, the tree comes out of synthesis either like
// this or as 3:2 compressors in LUTs, depending on the names around it; the compressors need a tenth more wires.
module y8_tree36 #(parameter W = 17) (
    input  wire              clk,
    input  wire [36*W-1:0]   a,
    input  wire [35:0]       c,
    output reg signed [24:0] s
);
    reg  [W+1:0] l1 [0:8];
    reg  [W+3:0] l2 [0:2];
    reg  [2:0]   c1 [0:8];
    reg  [4:0]   c2 [0:2];
    integer j;
    function [W:0] add1(input [W-1:0] x, y);   add1 = {x[W-1], x} + {y[W-1], y};       endfunction
    function [W+1:0] add2(input [W:0] x, y);   add2 = {x[W], x} + {y[W], y};           endfunction
    function [W+2:0] add3(input [W+1:0] x, y); add3 = {x[W+1], x} + {y[W+1], y};       endfunction
    function [W+3:0] add4(input [W+2:0] x, input [W+1:0] y); add4 = {x[W+2], x} + {{2{y[W+1]}}, y}; endfunction
    wire [W+4:0] m0 = {l2[0][W+3], l2[0]} + {l2[1][W+3], l2[1]};
    wire [W+4:0] m1 = {l2[2][W+3], l2[2]} + {{(W-2){1'b0}}, {2'b0, c2[0]} + {2'b0, c2[1]} + {2'b0, c2[2]}};
    wire [W+5:0] m  = {m0[W+4], m0} + {m1[W+4], m1};
    always @(posedge clk) begin
        for (j = 0; j < 9; j = j + 1) begin
            l1[j] <= add2(add1(a[(4*j)*W +: W], a[(4*j+1)*W +: W]), add1(a[(4*j+2)*W +: W], a[(4*j+3)*W +: W]));
            c1[j] <= {2'b0, c[4*j]} + {2'b0, c[4*j+1]} + {2'b0, c[4*j+2]} + {2'b0, c[4*j+3]};
        end
        for (j = 0; j < 3; j = j + 1) begin
            l2[j] <= add4(add3(l1[3*j], l1[3*j+1]), l1[3*j+2]);
            c2[j] <= {2'b0, c1[3*j]} + {2'b0, c1[3*j+1]} + {2'b0, c1[3*j+2]};
        end
        s <= {{(19-W){m[W+5]}}, m};
    end
endmodule
