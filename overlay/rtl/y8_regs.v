// AXI3 slave for the general-purpose port of the processing system: 32-bit registers, bursts of any length, one access
// at a time. Every signal that leaves the module comes from a flip-flop.
module y8_regs (
    input  wire        clk, rst,
    input  wire [11:0] awid, input wire [31:0] awaddr, input wire awvalid, output reg awready,
    input  wire [31:0] wdata, input wire wlast, input wire wvalid, output reg wready,
    output reg  [11:0] bid, output reg bvalid, input wire bready,
    input  wire [11:0] arid, input wire [31:0] araddr, input wire [3:0] arlen, input wire arvalid, output reg arready,
    output reg  [11:0] rid, output reg [31:0] rdata, output reg rlast, output reg rvalid, input wire rready,
    // register side: a write takes one clock; read data must follow the address by two clocks
    output reg         we,
    output reg  [7:2]  wa,
    output reg  [31:0] wd,
    output reg  [7:2]  ra,
    input  wire [31:0] rd
);
    reg [7:2] wnext;
    reg [3:0] beats;
    reg [2:0] step;             // 0 idle, 1 address, 2 and 3 wait, 4 offered
    always @(posedge clk) begin
        we <= 0;
        if (awready && awvalid) begin
            awready <= 0;
            bid     <= awid;
            wnext   <= awaddr[7:2];
            wready  <= 1;
        end
        if (wready && wvalid) begin
            we    <= 1;
            wa    <= wnext;
            wd    <= wdata;
            wnext <= wnext + 1'b1;
            if (wlast) begin wready <= 0; bvalid <= 1; end
        end
        if (bvalid && bready) begin bvalid <= 0; awready <= 1; end

        case (step)
            0: if (arready && arvalid) begin
                arready <= 0;
                rid     <= arid;
                beats   <= arlen;
                ra      <= araddr[7:2];
                step    <= 1;
            end
            1: step <= 2;
            2: step <= 3;
            3: begin
                rdata  <= rd;
                rlast  <= beats == 0;
                rvalid <= 1;
                step   <= 4;
            end
            4: if (rready) begin
                rvalid <= 0;
                ra     <= ra + 1'b1;
                beats  <= beats - 1'b1;
                step   <= rlast ? 0 : 1;
                if (rlast) arready <= 1;
            end
            default: step <= 0;
        endcase
        if (rst) begin
            awready <= 1; wready <= 0; bvalid <= 0; arready <= 1; rvalid <= 0; step <= 0; we <= 0;
        end
    end
endmodule
