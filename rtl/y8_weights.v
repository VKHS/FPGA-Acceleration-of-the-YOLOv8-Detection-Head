// Weight memory: NO x 8 banks of 72-bit words, one 3 x 3 kernel of 8-bit weights per word. Registers collect the
// 9*NO input beats of one address, then all banks are written at once. The banks of the odd channels are read one
// clock later than the even ones, which staggers the operands of the DSP cascades without any delay registers.
// Even channels follow the address by five clocks, odd ones by six. The load side is registered once, with the beat
// number already decoded, because it spans the whole chip.
module y8_weights #(parameter NO = 4, AW = 10) (
    input  wire              clk,
    input  wire              beat,       // a load beat
    input  wire [6:0]        beat_no,    // 0 .. 9*NO-1
    input  wire [63:0]       d,
    input  wire              wr,         // the clock after the last beat of an address
    input  wire [AW-1:0]     wa,
    input  wire [AW-1:0]     ra,
    output wire [NO*576-1:0] w
);
    reg [NO*576-1:0] row;
    reg [9*NO-1:0]   en;
    reg [63:0]       d_q;
    reg              wr_q;
    reg [AW-1:0]     wa_q;
    integer j;
    always @(posedge clk) begin
        d_q  <= d;
        wr_q <= wr;
        wa_q <= wa;
        for (j = 0; j < 9 * NO; j = j + 1) begin
            en[j] <= beat && beat_no == j;
            if (en[j]) row[j*64 +: 64] <= d_q;
        end
    end
    reg [AW-1:0] r1, r2, r3;
    always @(posedge clk) {r1, r2, r3} <= {ra, r1, r2};
    genvar b;
    generate
        for (b = 0; b < NO * 8; b = b + 1) begin : bank
            y8_ram #(72, AW) u (.clk(clk), .we(wr_q), .wa(wa_q), .wd(row[b*72 +: 72]), .ra(b % 2 ? r3 : r2), .rd(w[b*72 +: 72]));
        end
    endgenerate
endmodule
