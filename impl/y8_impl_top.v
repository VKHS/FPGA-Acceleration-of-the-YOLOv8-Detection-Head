// Place-and-route harness: the accelerator between registers, four package pins. The stream words come from a shift
// register, the outputs collapse into one registered parity bit, so every path that is timed lies inside the core or
// between registers, as behind the AXI DMA of a complete design.
module y8_impl_top (
    input  wire clk,
    input  wire rst_in,
    input  wire d,
    output reg  q
);
    (* keep *) reg rst, d1;
    reg  [65:0] sr;
    wire        s_ready, m_valid, m_last;
    wire [63:0] m_data;
    wire [3:0]  state;
    reg  [63:0] m1;
    reg  [15:0] x1;
    reg  [3:0]  x2;
    reg  [6:0]  f1;
    integer i;
    always @(posedge clk) begin
        rst <= rst_in;
        d1  <= d;
        sr  <= {sr[64:0], d1};
        m1  <= m_data;
        f1  <= {state, s_ready, m_valid, m_last};
        for (i = 0; i < 16; i = i + 1) x1[i] <= ^m1[i*4 +: 4];
        for (i = 0; i < 4; i = i + 1) x2[i] <= ^x1[i*4 +: 4];
        q <= ^x2 ^ ^f1;
    end
    reg [63:0] s_data;
    reg        s_valid, m_ready;
    always @(posedge clk) begin
        s_data  <= sr[63:0];
        s_valid <= sr[64];
        m_ready <= sr[65];
    end
    y8_head_core u_core (.clk(clk), .rst(rst), .s_tdata(s_data), .s_tvalid(s_valid), .s_tready(s_ready), .m_tdata(m_data),
                         .m_tvalid(m_valid), .m_tlast(m_last), .m_tready(m_ready), .o_state(state));
endmodule
