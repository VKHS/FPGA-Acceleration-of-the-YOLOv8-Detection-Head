// Line buffer of four rows in twelve banks (row mod 4, column mod 3) of 64-bit words, and the 3 x 3 x 8 window mux.
// One write and one full window read per clock. x follows the read addresses by five clocks.
module y8_linebuf #(parameter AW = 9) (
    input  wire            clk,
    input  wire [11:0]     we,          // bank 3*r + c
    input  wire [AW-1:0]   waddr,
    input  wire [63:0]     wdata,
    input  wire [3*AW-1:0] raddr,       // one address per bank column
    input  wire            k1,          // 1x1 mode: banks 0..8 are the nine kernel positions
    input  wire [1:0]      cr, cc,      // bank row and column of the centre pixel
    input  wire [8:0]      off,         // kernel position k lies outside the map
    input  wire [7:0]      zx,
    output reg  [575:0]    x
);
    wire [63:0] rd [0:11];
    genvar b;
    generate
        for (b = 0; b < 12; b = b + 1) begin : bank
            y8_ram #(64, AW) u (.clk(clk), .we(we[b]), .wa(waddr), .wd(wdata), .ra(raddr[(b%3)*AW +: AW]), .rd(rd[b]));
        end
    endgenerate
    // the memory answers three clocks after the address; the selection travels along and is decoded one clock ahead, so
    // each multiplexer fits one LUT6 per bit: four rows and two select bits, then three columns, the zero point, two select bits
    reg [1:0]  cr1, cr2, cc1, cc2, cc3;
    reg        k11, k12, k13;
    reg [8:0]  of1, of2, of3;
    reg [1:0]  rs [0:2];                // bank row of kernel row r
    reg [1:0]  cs [0:8];                // bank column of kernel position k, 3: outside the map
    reg [63:0] rm [0:8];                // [3*r + bank column]
    integer r, c, k;
    function [1:0] column(input [1:0] centre, input integer dc, input plain);
        reg [2:0] t;
        begin
            t = plain ? dc : {1'b0, centre} + dc + 3'd2;    // centre - 1 + dc, modulo 3
            column = t >= 6 ? t - 3'd6 : t >= 3 && !plain ? t - 3'd3 : t;
        end
    endfunction
    always @(posedge clk) begin
        {cr1, cr2} <= {cr, cr1};
        {cc1, cc2, cc3} <= {cc, cc1, cc2};
        {k11, k12, k13} <= {k1, k11, k12};
        {of1, of2, of3} <= {off, of1, of2};
        for (r = 0; r < 3; r = r + 1) begin
            rs[r] <= k12 ? r[1:0] : cr2 + r[1:0] - 2'd1;
            for (c = 0; c < 3; c = c + 1)
                case (rs[r])
                    2'd0: rm[3*r+c] <= rd[c];
                    2'd1: rm[3*r+c] <= rd[3+c];
                    2'd2: rm[3*r+c] <= rd[6+c];
                    2'd3: rm[3*r+c] <= rd[9+c];
                endcase
        end
        for (k = 0; k < 9; k = k + 1) begin
            cs[k] <= of3[k] ? 2'd3 : column(cc3, k % 3, k13);
            case (cs[k])
                2'd0: x[k*64 +: 64] <= rm[(k/3)*3];
                2'd1: x[k*64 +: 64] <= rm[(k/3)*3+1];
                2'd2: x[k*64 +: 64] <= rm[(k/3)*3+2];
                2'd3: x[k*64 +: 64] <= {8{zx}};
            endcase
        end
    end
endmodule

// Simple dual-port block RAM with registered address and output register: data three clocks after the address. The word
// is kept in two halves of at most 36 bits, which costs the same blocks as one word of 72 and avoids a fault of the
// open-source synthesis (docs/09-verification.md, Section 9.6).
module y8_ram #(parameter W = 64, AW = 9) (
    input  wire          clk, we,
    input  wire [AW-1:0] wa, ra,
    input  wire [W-1:0]  wd,
    output wire [W-1:0]  rd
);
    localparam H = W / 2;
    y8_ram_half #(H, AW)     lo (.clk(clk), .we(we), .wa(wa), .ra(ra), .wd(wd[H-1:0]), .rd(rd[H-1:0]));
    y8_ram_half #(W - H, AW) hi (.clk(clk), .we(we), .wa(wa), .ra(ra), .wd(wd[W-1:H]), .rd(rd[W-1:H]));
endmodule

module y8_ram_half #(parameter W = 32, AW = 9) (
    input  wire          clk, we,
    input  wire [AW-1:0] wa, ra,
    input  wire [W-1:0]  wd,
    output reg  [W-1:0]  rd
);
    (* ram_style = "block" *) reg [W-1:0] mem [0:(1<<AW)-1];
    reg [AW-1:0] ra1;
    reg [W-1:0]  q;
    always @(posedge clk) begin
        if (we) mem[wa] <= wd;
        ra1 <= ra;
        q   <= mem[ra1];
        rd  <= q;
    end
endmodule
