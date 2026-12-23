// Everything between the ports of the processing system: registers, DMA, accelerator. sim/test_overlay.py simulates this
// module; y8_overlay.v connects it to the PS7 block.
module y8_pl (
    input  wire        clk, rst,
    input  wire [11:0] gp_awid, input wire [31:0] gp_awaddr, input wire gp_awvalid, output wire gp_awready,
    input  wire [31:0] gp_wdata, input wire gp_wlast, input wire gp_wvalid, output wire gp_wready,
    output wire [11:0] gp_bid, output wire gp_bvalid, input wire gp_bready,
    input  wire [11:0] gp_arid, input wire [31:0] gp_araddr, input wire [3:0] gp_arlen, input wire gp_arvalid, output wire gp_arready,
    output wire [11:0] gp_rid, output wire [31:0] gp_rdata, output wire gp_rlast, output wire gp_rvalid, input wire gp_rready,
    output wire [31:0] hp_araddr, output wire [3:0] hp_arlen, output wire hp_arvalid, input wire hp_arready,
    input  wire [63:0] hp_rdata, input wire [1:0] hp_rresp, input wire hp_rvalid, output wire hp_rready,
    output wire [31:0] hp_awaddr, output wire [3:0] hp_awlen, output wire hp_awvalid, input wire hp_awready,
    output wire [63:0] hp_wdata, output wire hp_wlast, output wire hp_wvalid, input wire hp_wready,
    input  wire [1:0]  hp_bresp, input wire hp_bvalid, output wire hp_bready,
    output reg  [3:0]  led
);
    wire        we;
    wire [7:2]  wa, ra;
    wire [31:0] wd, rd;
    y8_regs u_regs (.clk(clk), .rst(rst), .awid(gp_awid), .awaddr(gp_awaddr), .awvalid(gp_awvalid), .awready(gp_awready),
        .wdata(gp_wdata), .wlast(gp_wlast), .wvalid(gp_wvalid), .wready(gp_wready), .bid(gp_bid), .bvalid(gp_bvalid), .bready(gp_bready),
        .arid(gp_arid), .araddr(gp_araddr), .arlen(gp_arlen), .arvalid(gp_arvalid), .arready(gp_arready),
        .rid(gp_rid), .rdata(gp_rdata), .rlast(gp_rlast), .rvalid(gp_rvalid), .rready(gp_rready),
        .we(we), .wa(wa), .wd(wd), .ra(ra), .rd(rd));

    wire [63:0] f_data, g_data, s_data, m_data, w_data;
    wire        f_valid, f_ready, g_valid, g_ready, s_valid, s_ready, m_last, m_valid, m_ready, w_last, w_valid, w_ready, core_rst, error;
    wire [3:0]  state;
    reg  [3:0]  seen;                       // the state as the DMA and the LEDs see it, one clock later: they sit at the other end
    wire [1:0]  busy;
    always @(posedge clk) seen <= state;
    y8_dma u_dma (.clk(clk), .rst(rst), .we(we), .wa(wa), .wd(wd), .ra(ra), .rd(rd),
        .araddr(hp_araddr), .arlen(hp_arlen), .arvalid(hp_arvalid), .arready(hp_arready),
        .rdata(hp_rdata), .rresp(hp_rresp), .rvalid(hp_rvalid), .rready(hp_rready),
        .awaddr(hp_awaddr), .awlen(hp_awlen), .awvalid(hp_awvalid), .awready(hp_awready),
        .wdata(hp_wdata), .wlast(hp_wlast), .wvalid(hp_wvalid), .wready(hp_wready), .bresp(hp_bresp), .bvalid(hp_bvalid), .bready(hp_bready),
        .m_tdata(f_data), .m_tvalid(f_valid), .m_tready(f_ready), .s_tdata(w_data), .s_tlast(w_last), .s_tvalid(w_valid), .s_tready(w_ready),
        .core_rst(core_rst), .core_state(seen), .busy(busy), .error(error));

    // the accelerator sits away from the edge of the processing system: register slices on the way
    reg c_rst, d_rst;
    always @(posedge clk) begin d_rst <= rst || core_rst; c_rst <= d_rst; end
    y8_slice #(64) u_in0 (.clk(clk), .rst(d_rst), .d(f_data), .dv(f_valid), .dr(f_ready), .q(g_data), .qv(g_valid), .qr(g_ready));
    y8_slice #(64) u_in1 (.clk(clk), .rst(d_rst), .d(g_data), .dv(g_valid), .dr(g_ready), .q(s_data), .qv(s_valid), .qr(s_ready));
    y8_slice #(65) u_out (.clk(clk), .rst(d_rst), .d({m_last, m_data}), .dv(m_valid), .dr(m_ready), .q({w_last, w_data}), .qv(w_valid), .qr(w_ready));
    y8_head_core u_core (.clk(clk), .rst(c_rst), .s_tdata(s_data), .s_tvalid(s_valid), .s_tready(s_ready),
                         .m_tdata(m_data), .m_tvalid(m_valid), .m_tlast(m_last), .m_tready(m_ready), .o_state(state));

    // LD0 blinks with the clock of the logic, LD1: a layer is in work, LD2: a transfer is running, LD3: a transfer failed
    reg [26:0] beat;
    always @(posedge clk) begin
        beat <= rst ? 27'b0 : beat + 1'b1;
        led  <= {error, |busy, seen != 0, beat[26]};
    end
endmodule

// Register slice with one spare place: full rate, and neither handshake passes through combinationally.
module y8_slice #(parameter W = 64) (
    input  wire         clk, rst,
    input  wire [W-1:0] d, input wire dv, output wire dr,
    output reg  [W-1:0] q, output reg qv, input wire qr
);
    reg [W-1:0] spare;
    reg         full;
    assign dr = !full;
    always @(posedge clk) begin
        if (!full) spare <= d;
        if (!qv || qr) begin
            q    <= full ? spare : d;
            qv   <= full || dv;
            full <= 0;
        end else if (dv) full <= 1;
        if (rst) begin qv <= 0; full <= 0; end
    end
endmodule
