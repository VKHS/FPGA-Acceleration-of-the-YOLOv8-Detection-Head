// Best class of every cell and the list of the cells that pass the threshold. Four logits per clock at most.
// Equal logits keep the lower class index. The list holds score, class, row and column in raster order.
module y8_class_filter (
    input  wire              clk, clear, en,
    input  wire              valid, first, last,
    input  wire [4:0]        co,
    input  wire signed [7:0] v0, v1, v2, v3,
    input  wire [6:0]        x, y,
    input  wire signed [15:0] thr,
    output reg  [10:0]       count,
    output reg               overflow,
    input  wire [9:0]        ra,
    output reg  [28:0]       rd
);
    reg signed [7:0] m01, m23, m4, best;
    reg a01, a23;
    reg [1:0] a4;
    reg [6:0] arg;
    reg [4:0] co1, co2;
    reg val1, val2, fst1, fst2, lst1, lst2, done;
    reg [6:0] x1, x2, x3, y1, y2, y3;
    (* ram_style = "block" *) reg [28:0] mem [0:1023];
    wire pass = done && best > thr;
    always @(posedge clk) begin
        m01 <= v1 > v0 ? v1 : v0;  a01 <= v1 > v0;
        m23 <= v3 > v2 ? v3 : v2;  a23 <= v3 > v2;
        {val1, fst1, lst1, co1, x1, y1} <= {valid & en, first, last, co, x, y};
        m4 <= m23 > m01 ? m23 : m01;
        a4 <= m23 > m01 ? {1'b1, a23} : {1'b0, a01};
        {val2, fst2, lst2, co2, x2, y2} <= {val1, fst1, lst1, co1, x1, y1};
        if (val2 && (fst2 || m4 > best)) begin
            best <= m4;
            arg  <= {co2, a4};
        end
        done <= val2 & lst2;
        {x3, y3} <= {x2, y2};
        if (clear) begin
            count <= 0;
            overflow <= 0;
        end else if (pass) begin
            if (count[10]) overflow <= 1;
            else count <= count + 1'b1;
        end
        if (pass && !count[10]) mem[count[9:0]] <= {best, arg, y3, x3};
        rd <= mem[ra];
    end
endmodule
