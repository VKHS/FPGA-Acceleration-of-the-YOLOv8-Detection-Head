// The overlay for the PYNQ-Z2: PS7 block, clock, reset, and the logic between a general-purpose port (registers) and a
// high-performance port (data). The processor's own pins (DDR3, MIO) belong to the processing system and are not touched.
module y8_overlay (output wire [3:0] led);
    wire [3:0]  fclk, fresetn;
    wire        clk;
    BUFG u_bufg (.I(fclk[0]), .O(clk));
    reg  [7:0]  up = 8'h00;
    reg         rst = 1'b1;
    always @(posedge clk) begin up <= {up[6:0], fresetn[0]}; rst <= !(&up); end

    wire [11:0] gp_awid, gp_bid, gp_arid, gp_rid;
    wire [31:0] gp_awaddr, gp_wdata, gp_araddr, gp_rdata, hp_araddr, hp_awaddr;
    wire [63:0] hp_rdata, hp_wdata;
    wire [3:0]  gp_arlen, hp_arlen, hp_awlen;
    wire [1:0]  hp_rresp, hp_bresp;
    wire gp_awvalid, gp_awready, gp_wlast, gp_wvalid, gp_wready, gp_bvalid, gp_bready, gp_arvalid, gp_arready, gp_rlast, gp_rvalid, gp_rready;
    wire hp_arvalid, hp_arready, hp_rvalid, hp_rready, hp_awvalid, hp_awready, hp_wlast, hp_wvalid, hp_wready, hp_bvalid, hp_bready;

    (* keep *) PS7 u_ps7 (
        .FCLKCLK(fclk), .FCLKRESETN(fresetn), .FPGAIDLEN(1'b1),
        // the same levels as in files of Vivado; place and route ties every other unused input to zero
        .DDRARB(4'b0000), .EMIOUART0RX(1'b1), .EMIOUART1RX(1'b1),
        // general-purpose port 0, 32 bits, the processor is the master: 0x4000_0000 to 0x7FFF_FFFF
        .MAXIGP0ACLK(clk),
        .MAXIGP0AWID(gp_awid), .MAXIGP0AWADDR(gp_awaddr), .MAXIGP0AWVALID(gp_awvalid), .MAXIGP0AWREADY(gp_awready),
        .MAXIGP0WDATA(gp_wdata), .MAXIGP0WLAST(gp_wlast), .MAXIGP0WVALID(gp_wvalid), .MAXIGP0WREADY(gp_wready),
        .MAXIGP0BID(gp_bid), .MAXIGP0BRESP(2'b00), .MAXIGP0BVALID(gp_bvalid), .MAXIGP0BREADY(gp_bready),
        .MAXIGP0ARID(gp_arid), .MAXIGP0ARADDR(gp_araddr), .MAXIGP0ARLEN(gp_arlen), .MAXIGP0ARVALID(gp_arvalid), .MAXIGP0ARREADY(gp_arready),
        .MAXIGP0RID(gp_rid), .MAXIGP0RDATA(gp_rdata), .MAXIGP0RRESP(2'b00), .MAXIGP0RLAST(gp_rlast), .MAXIGP0RVALID(gp_rvalid), .MAXIGP0RREADY(gp_rready),
        // high-performance port 0, 64 bits, the logic is the master: 8 bytes per beat, incrementing addresses
        .SAXIHP0ACLK(clk), .SAXIHP0RDISSUECAP1EN(1'b0), .SAXIHP0WRISSUECAP1EN(1'b0),
        .SAXIHP0ARADDR(hp_araddr), .SAXIHP0ARLEN(hp_arlen), .SAXIHP0ARVALID(hp_arvalid), .SAXIHP0ARREADY(hp_arready), .SAXIHP0ARID(6'b0),
        .SAXIHP0ARSIZE(2'b11), .SAXIHP0ARBURST(2'b01), .SAXIHP0ARCACHE(4'b0011), .SAXIHP0ARPROT(3'b000), .SAXIHP0ARLOCK(2'b00), .SAXIHP0ARQOS(4'b0000),
        .SAXIHP0RDATA(hp_rdata), .SAXIHP0RRESP(hp_rresp), .SAXIHP0RVALID(hp_rvalid), .SAXIHP0RREADY(hp_rready),
        .SAXIHP0AWADDR(hp_awaddr), .SAXIHP0AWLEN(hp_awlen), .SAXIHP0AWVALID(hp_awvalid), .SAXIHP0AWREADY(hp_awready), .SAXIHP0AWID(6'b0),
        .SAXIHP0AWSIZE(2'b11), .SAXIHP0AWBURST(2'b01), .SAXIHP0AWCACHE(4'b0011), .SAXIHP0AWPROT(3'b000), .SAXIHP0AWLOCK(2'b00), .SAXIHP0AWQOS(4'b0000),
        .SAXIHP0WDATA(hp_wdata), .SAXIHP0WSTRB(8'hFF), .SAXIHP0WLAST(hp_wlast), .SAXIHP0WID(6'b0), .SAXIHP0WVALID(hp_wvalid), .SAXIHP0WREADY(hp_wready),
        .SAXIHP0BRESP(hp_bresp), .SAXIHP0BVALID(hp_bvalid), .SAXIHP0BREADY(hp_bready)
    );

    y8_pl u_pl (.clk(clk), .rst(rst),
        .gp_awid(gp_awid), .gp_awaddr(gp_awaddr), .gp_awvalid(gp_awvalid), .gp_awready(gp_awready),
        .gp_wdata(gp_wdata), .gp_wlast(gp_wlast), .gp_wvalid(gp_wvalid), .gp_wready(gp_wready), .gp_bid(gp_bid), .gp_bvalid(gp_bvalid), .gp_bready(gp_bready),
        .gp_arid(gp_arid), .gp_araddr(gp_araddr), .gp_arlen(gp_arlen), .gp_arvalid(gp_arvalid), .gp_arready(gp_arready),
        .gp_rid(gp_rid), .gp_rdata(gp_rdata), .gp_rlast(gp_rlast), .gp_rvalid(gp_rvalid), .gp_rready(gp_rready),
        .hp_araddr(hp_araddr), .hp_arlen(hp_arlen), .hp_arvalid(hp_arvalid), .hp_arready(hp_arready),
        .hp_rdata(hp_rdata), .hp_rresp(hp_rresp), .hp_rvalid(hp_rvalid), .hp_rready(hp_rready),
        .hp_awaddr(hp_awaddr), .hp_awlen(hp_awlen), .hp_awvalid(hp_awvalid), .hp_awready(hp_awready),
        .hp_wdata(hp_wdata), .hp_wlast(hp_wlast), .hp_wvalid(hp_wvalid), .hp_wready(hp_wready), .hp_bresp(hp_bresp), .hp_bvalid(hp_bvalid), .hp_bready(hp_bready),
        .led(led));
endmodule
