// Two bit planes over the cells of one scale (up to 128 rows of 80): M marks the candidates, D also their neighbours.
// A start pulse clears both and then replays the candidate list, three clocks per candidate. While a layer runs, two
// scanners (processing position p, loading position q) each see the bit of their current cell in a register.
module y8_marks (
    input  wire        clk, rst, start,
    input  wire [10:0] count,
    output reg  [9:0]  ra,
    input  wire [28:0] rd,
    output wire        busy,
    input  wire        p_load, p_step, p_plane,   // plane 0: M, 1: D
    input  wire [6:0]  p_row,
    output wire        p_bit,
    input  wire        q_load, q_step, q_plane,
    input  wire [6:0]  q_row,
    output wire        q_bit
);
    localparam IDLE = 0, CLEAR = 1, FETCH = 2, WAIT = 3, SET0 = 4, SET1 = 5, SET2 = 6;
    reg [2:0] st;
    reg [6:0] row, cy;
    reg [79:0] bitc, near;
    reg [10:0] n;
    (* ram_style = "distributed" *) reg [79:0] mm [0:127];
    (* ram_style = "distributed" *) reg [79:0] md [0:127];
    assign busy = st != IDLE;
    wire [6:0]  a   = busy ? row : p_row;
    wire [79:0] mma = mm[a], mda = md[a];
    wire        wem = st == CLEAR || st == SET1;
    wire        wed = st == CLEAR || st == SET0 || st == SET1 || st == SET2;
    always @(posedge clk) begin
        if (wem) mm[a] <= st == CLEAR ? 80'b0 : mma | bitc;
        if (wed) md[a] <= st == CLEAR ? 80'b0 : mda | near;
    end
    wire [6:0] fx = rd[6:0], fy = rd[13:7];
    always @(posedge clk) begin
        case (st)
            IDLE:  if (start) begin st <= CLEAR; row <= 0; n <= 0; ra <= 0; end
            CLEAR: begin row <= row + 1'b1; if (&row) st <= count == 0 ? IDLE : FETCH; end
            FETCH: st <= WAIT;                                             // the list memory answers
            WAIT: begin
                bitc <= 80'b1 << fx;
                near <= (80'b1 << fx) | (80'b1 << (fx + 7'd1)) | ((80'b1 << fx) >> 1);
                cy   <= fy;
                row  <= fy - 7'd1;                                         // row -1 wraps to 127, which no cell uses
                n    <= n + 1'b1;
                ra   <= ra + 1'b1;
                st   <= SET0;
            end
            SET0: begin row <= cy;        st <= SET1; end
            SET1: begin row <= cy + 7'd1; st <= SET2; end
            SET2: st <= n == count ? IDLE : FETCH;
            default: st <= IDLE;
        endcase
        if (rst) st <= IDLE;
    end
    reg [79:0] ps, qs;
    always @(posedge clk) begin
        if (p_load)      ps <= p_plane ? md[a] : mm[a];
        else if (p_step) ps <= ps >> 1;
        if (q_load)      qs <= q_plane ? md[q_row] : mm[q_row];
        else if (q_step) qs <= qs >> 1;
    end
    assign p_bit = ps[0];
    assign q_bit = qs[0];
endmodule
