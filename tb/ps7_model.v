// Stand-in for the PS7 block in simulation: only the pins that the overlay uses, each behind a variable that
// tb_overlay.cpp reads or writes. The same test bench drives the Verilog sources and the netlist read back from the
// bitstream, because both contain one instance u_ps7 of this module.
module PS7 (
    output wire [3:0]  FCLKCLK, FCLKRESETN,
    input  wire        FPGAIDLEN, EMIOUART0RX, EMIOUART1RX,
    input  wire [3:0]  DDRARB,
    input  wire        MAXIGP0ACLK,
    output wire [11:0] MAXIGP0AWID, MAXIGP0ARID,
    output wire [31:0] MAXIGP0AWADDR, MAXIGP0ARADDR, MAXIGP0WDATA,
    output wire [3:0]  MAXIGP0ARLEN,
    output wire        MAXIGP0AWVALID, MAXIGP0WLAST, MAXIGP0WVALID, MAXIGP0BREADY, MAXIGP0ARVALID, MAXIGP0RREADY,
    input  wire        MAXIGP0AWREADY, MAXIGP0WREADY, MAXIGP0BVALID, MAXIGP0ARREADY, MAXIGP0RLAST, MAXIGP0RVALID,
    input  wire [11:0] MAXIGP0BID, MAXIGP0RID,
    input  wire [1:0]  MAXIGP0BRESP, MAXIGP0RRESP,
    input  wire [31:0] MAXIGP0RDATA,
    input  wire        SAXIHP0ACLK, SAXIHP0RDISSUECAP1EN, SAXIHP0WRISSUECAP1EN,
    input  wire [31:0] SAXIHP0ARADDR, SAXIHP0AWADDR,
    input  wire [3:0]  SAXIHP0ARLEN, SAXIHP0AWLEN, SAXIHP0ARCACHE, SAXIHP0AWCACHE, SAXIHP0ARQOS, SAXIHP0AWQOS,
    input  wire [5:0]  SAXIHP0ARID, SAXIHP0AWID, SAXIHP0WID,
    input  wire [1:0]  SAXIHP0ARSIZE, SAXIHP0AWSIZE, SAXIHP0ARBURST, SAXIHP0AWBURST, SAXIHP0ARLOCK, SAXIHP0AWLOCK,
    input  wire [2:0]  SAXIHP0ARPROT, SAXIHP0AWPROT,
    input  wire        SAXIHP0ARVALID, SAXIHP0RREADY, SAXIHP0AWVALID, SAXIHP0WLAST, SAXIHP0WVALID, SAXIHP0BREADY,
    output wire        SAXIHP0ARREADY, SAXIHP0RVALID, SAXIHP0AWREADY, SAXIHP0WREADY, SAXIHP0BVALID,
    output wire [63:0] SAXIHP0RDATA,
    output wire [1:0]  SAXIHP0RRESP, SAXIHP0BRESP,
    input  wire [63:0] SAXIHP0WDATA,
    input  wire [7:0]  SAXIHP0WSTRB
);
    // what the processing system drives
    reg         fclk /*verilator public_flat_rw*/ = 0, fresetn /*verilator public_flat_rw*/ = 0;
    reg  [11:0] awid /*verilator public_flat_rw*/ = 0, arid /*verilator public_flat_rw*/ = 0;
    reg  [31:0] awaddr /*verilator public_flat_rw*/ = 0, araddr /*verilator public_flat_rw*/ = 0, wdata /*verilator public_flat_rw*/ = 0;
    reg  [3:0]  arlen /*verilator public_flat_rw*/ = 0;
    reg         awvalid /*verilator public_flat_rw*/ = 0, wlast /*verilator public_flat_rw*/ = 0, wvalid /*verilator public_flat_rw*/ = 0;
    reg         bready /*verilator public_flat_rw*/ = 0, arvalid /*verilator public_flat_rw*/ = 0, rready /*verilator public_flat_rw*/ = 0;
    reg         hp_arready /*verilator public_flat_rw*/ = 0, hp_rvalid /*verilator public_flat_rw*/ = 0, hp_awready /*verilator public_flat_rw*/ = 0;
    reg         hp_wready /*verilator public_flat_rw*/ = 0, hp_bvalid /*verilator public_flat_rw*/ = 0;
    reg  [63:0] hp_rdata /*verilator public_flat_rw*/ = 0;
    assign FCLKCLK = {3'b000, fclk};
    assign FCLKRESETN = {4{fresetn}};
    assign {MAXIGP0AWID, MAXIGP0ARID, MAXIGP0AWADDR, MAXIGP0ARADDR, MAXIGP0WDATA, MAXIGP0ARLEN} = {awid, arid, awaddr, araddr, wdata, arlen};
    assign {MAXIGP0AWVALID, MAXIGP0WLAST, MAXIGP0WVALID, MAXIGP0BREADY, MAXIGP0ARVALID, MAXIGP0RREADY} = {awvalid, wlast, wvalid, bready, arvalid, rready};
    assign {SAXIHP0ARREADY, SAXIHP0RVALID, SAXIHP0AWREADY, SAXIHP0WREADY, SAXIHP0BVALID} = {hp_arready, hp_rvalid, hp_awready, hp_wready, hp_bvalid};
    assign SAXIHP0RDATA = hp_rdata;
    assign {SAXIHP0RRESP, SAXIHP0BRESP} = 4'b0000;
    // what the logic drives
    wire [2:0]  aclk /*verilator public_flat_rd*/ = {FPGAIDLEN, MAXIGP0ACLK, SAXIHP0ACLK};
    wire        o_awready /*verilator public_flat_rd*/ = MAXIGP0AWREADY, o_wready /*verilator public_flat_rd*/ = MAXIGP0WREADY;
    wire        o_bvalid /*verilator public_flat_rd*/ = MAXIGP0BVALID, o_arready /*verilator public_flat_rd*/ = MAXIGP0ARREADY;
    wire        o_rvalid /*verilator public_flat_rd*/ = MAXIGP0RVALID, o_rlast /*verilator public_flat_rd*/ = MAXIGP0RLAST;
    wire [11:0] o_bid /*verilator public_flat_rd*/ = MAXIGP0BID, o_rid /*verilator public_flat_rd*/ = MAXIGP0RID;
    wire [3:0]  o_resp /*verilator public_flat_rd*/ = {MAXIGP0BRESP, MAXIGP0RRESP};
    wire [31:0] o_rdata /*verilator public_flat_rd*/ = MAXIGP0RDATA;
    wire [31:0] h_araddr /*verilator public_flat_rd*/ = SAXIHP0ARADDR, h_awaddr /*verilator public_flat_rd*/ = SAXIHP0AWADDR;
    wire [3:0]  h_arlen /*verilator public_flat_rd*/ = SAXIHP0ARLEN, h_awlen /*verilator public_flat_rd*/ = SAXIHP0AWLEN;
    wire        h_arvalid /*verilator public_flat_rd*/ = SAXIHP0ARVALID, h_rready /*verilator public_flat_rd*/ = SAXIHP0RREADY;
    wire        h_awvalid /*verilator public_flat_rd*/ = SAXIHP0AWVALID, h_wvalid /*verilator public_flat_rd*/ = SAXIHP0WVALID;
    wire        h_wlast /*verilator public_flat_rd*/ = SAXIHP0WLAST, h_bready /*verilator public_flat_rd*/ = SAXIHP0BREADY;
    wire [63:0] h_wdata /*verilator public_flat_rd*/ = SAXIHP0WDATA;
    // constants of the port: 8 bytes per beat, incrementing, bufferable, all byte lanes, identifier 0
    wire        h_fixed /*verilator public_flat_rd*/ = {SAXIHP0ARSIZE, SAXIHP0AWSIZE, SAXIHP0ARBURST, SAXIHP0AWBURST, SAXIHP0ARLOCK, SAXIHP0AWLOCK,
        SAXIHP0ARCACHE, SAXIHP0AWCACHE, SAXIHP0ARPROT, SAXIHP0AWPROT, SAXIHP0ARQOS, SAXIHP0AWQOS, SAXIHP0ARID, SAXIHP0AWID, SAXIHP0WID,
        SAXIHP0RDISSUECAP1EN, SAXIHP0WRISSUECAP1EN, SAXIHP0WSTRB, DDRARB, EMIOUART0RX, EMIOUART1RX} ==
        {2'b11, 2'b11, 2'b01, 2'b01, 2'b00, 2'b00, 4'b0011, 4'b0011, 3'b000, 3'b000, 4'b0000, 4'b0000, 6'd0, 6'd0, 6'd0, 2'b00, 8'hFF, 4'b0000, 2'b11};
endmodule

module BUFG (input wire I, output wire O);
    assign O = I;
endmodule
