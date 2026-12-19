// Block RAM and DSP slice for netlists that overlay/readback.py extracts from a bitstream. Written from AMD's user
// guides UG473 (memory resources) and UG479 (DSP48E1 slice); only modes that are implemented are accepted.

// One 18 Kb half of a block RAM. Every write enable pin belongs to four data bits; a 36 Kb memory is two of these halves.
module y8_rb_ram #(
    parameter RA = 18, RB = 18, WA = 18, WB = 18, SDP_R = 0, SDP_W = 0, UPPER = 0, MODE_A = "READ_FIRST", MODE_B = "READ_FIRST", DOA_REG = 0, DOB_REG = 0,
    parameter [17:0] SRVAL_A = 0, SRVAL_B = 0, parameter [16383:0] INIT = 0, parameter [2047:0] INITP = 0
) (
    input  wire        clka, ena, rsta, cea, rra, clkb, enb, rstb, ceb, rrb,
    input  wire [3:0]  wea,
    input  wire [7:0]  web,
    input  wire [13:0] adra, adrb,
    input  wire [15:0] dia, dib,
    input  wire [1:0]  dipa, dipb,
    output wire [15:0] doa, dob,
    output wire [1:0]  dopa, dopb
);
    reg [17:0] mem [0:1023];
    integer i;
    initial for (i = 0; i < 1024; i = i + 1) mem[i] = {INITP[2*i +: 2], INIT[16*i +: 16]};
    function [17:0] merge(input [17:0] old, input [17:0] data, input [3:0] we);
        merge = {we[2+UPPER] ? data[17] : old[17], we[UPPER] ? data[16] : old[16], we[3] ? data[15:12] : old[15:12],
                 we[2] ? data[11:8] : old[11:8], we[1] ? data[7:4] : old[7:4], we[0] ? data[3:0] : old[3:0]};
    endfunction
    wire [17:0] ina = {dipa, dia}, inb = {dipb, dib};
    reg  [17:0] qa = 0, qb = 0, ra = 0, rb = 0;
    wire writes_a = !SDP_W && WA == 18 && |wea, writes_b = !SDP_W && WB == 18 && |web[3:0];
    always @(posedge clka) begin
        if (ena) begin
            if (rsta) qa <= SRVAL_A;
            else if (SDP_R) qa <= mem[{adra[13:5], 1'b0}];
            else if (RA == 18 && !(MODE_A == "NO_CHANGE" && writes_a))
                qa <= MODE_A == "WRITE_FIRST" && writes_a ? merge(mem[adra[13:4]], ina, wea) : mem[adra[13:4]];
            if (writes_a) mem[adra[13:4]] <= merge(mem[adra[13:4]], ina, wea);
        end
        if (rra) ra <= SRVAL_A; else if (cea) ra <= qa;
    end
    generate
        if (SDP_R) begin : simple
            always @(posedge clka) begin
                if (ena) qb <= rsta ? SRVAL_B : mem[{adra[13:5], 1'b1}];
                if (rra) rb <= SRVAL_B; else if (cea) rb <= qb;
            end
        end else begin : true_dual
            always @(posedge clkb) begin
                if (enb) begin
                    if (rstb) qb <= SRVAL_B;
                    else if (RB == 18 && !(MODE_B == "NO_CHANGE" && writes_b))
                        qb <= MODE_B == "WRITE_FIRST" && writes_b ? merge(mem[adrb[13:4]], inb, web[3:0]) : mem[adrb[13:4]];
                end
                if (rrb) rb <= SRVAL_B; else if (ceb) rb <= qb;
            end
        end
        if (SDP_W) begin : wide
            always @(posedge clkb) if (enb) begin
                if (|web[3:0]) mem[{adrb[13:5], 1'b0}] <= merge(mem[{adrb[13:5], 1'b0}], ina, web[3:0]);
                if (|web[7:4]) mem[{adrb[13:5], 1'b1}] <= merge(mem[{adrb[13:5], 1'b1}], inb, web[7:4]);
            end
        end else if (WB == 18) begin : port_b
            always @(posedge clkb) if (enb && writes_b) mem[adrb[13:4]] <= merge(mem[adrb[13:4]], inb, web[3:0]);
        end
    endgenerate
    assign {dopa, doa} = DOA_REG ? ra : qa;
    assign {dopb, dob} = DOB_REG ? rb : qb;
endmodule

// DSP48E1: 25 x 18 multiplier, pre-adder, 48-bit adder with cascade. Carry input, OPMODE, ALUMODE (additions only), INMODE.
module y8_rb_dsp #(
    parameter AREG = 1, BREG = 1, ACASC = 1, BCASC = 1, CREG = 1, DREG = 1, ADREG = 1, MREG = 1, PREG = 1, OPREG = 1, ALREG = 1, INREG = 1, CIREG = 1, CSREG = 1,
    parameter DPORT = 0, ACIN_USED = 0, BCIN_USED = 0, parameter [6:0] INV_OP = 0, parameter [3:0] INV_AL = 0, parameter [4:0] INV_IN = 0, parameter INV_CI = 0
) (
    input  wire        clk, ci, cea1, cea2, ceb1, ceb2, cec, ced, cead, cem, cep, cectrl, cealumode, ceinmode, cecarryin,
    input  wire        rsta, rstb, rstc, rstd, rstm, rstp, rstctrl, rstalumode, rstinmode, rstallcarryin,
    input  wire [29:0] a, acin, input wire [17:0] b, bcin, input wire [47:0] c, pcin, input wire [24:0] d,
    input  wire [6:0]  op, input wire [3:0] al, input wire [4:0] in, input wire [2:0] cs,
    output wire [47:0] p, pcout, output wire [29:0] acout, output wire [17:0] bcout
);
    wire [29:0] a0 = ACIN_USED ? acin : a;
    wire [17:0] b0 = BCIN_USED ? bcin : b;
    reg  [29:0] a1r = 0, a2r = 0;
    reg  [17:0] b1r = 0, b2r = 0;
    reg  [47:0] cr = 0, pr = 0;
    reg  [24:0] dr = 0, adr = 0;
    reg  signed [42:0] mr = 0;
    reg  [6:0]  opr = 0;
    reg  [3:0]  alr = 0;
    reg  [4:0]  inr = 0;
    reg  [2:0]  csr = 0;
    reg         cir = 0;
    wire [6:0]  opi = op ^ INV_OP, opq = OPREG ? opr : opi;
    wire [3:0]  ali = al ^ INV_AL, alq = ALREG ? alr : ali;
    wire [4:0]  ini = in ^ INV_IN, inq = INREG ? inr : ini;
    wire        cii = ci ^ INV_CI, ciq = CIREG ? cir : cii;
    wire [2:0]  csq = CSREG ? csr : cs;
    wire [29:0] a1 = AREG == 2 ? a1r : a0, a2 = AREG == 0 ? a0 : a2r;
    wire [17:0] b1 = BREG == 2 ? b1r : b0, b2 = BREG == 0 ? b0 : b2r;
    wire [24:0] dq = DREG ? dr : d;
    wire [24:0] am = inq[1] ? 25'b0 : inq[0] ? a1[24:0] : a2[24:0], dm = inq[2] ? dq : 25'b0;
    wire [24:0] ad = inq[3] ? dm - am : dm + am;
    wire signed [24:0] ma = DPORT ? (ADREG ? adr : ad) : am;
    wire signed [17:0] mb = inq[4] ? b1 : b2;
    wire signed [42:0] m = ma * mb, mq = MREG ? mr : m;
    wire [47:0] cq = CREG ? cr : c;
    reg  [47:0] x, y, z;
    always @* begin
        case (opq[1:0]) 2'd0: x = 0; 2'd1: x = {{5{mq[42]}}, mq}; 2'd2: x = p; 2'd3: x = {a2, b2}; endcase
        case (opq[3:2]) 2'd0: y = 0; 2'd1: y = 0; 2'd2: y = {48{1'b1}}; 2'd3: y = cq; endcase
        case (opq[6:4]) 3'd0: z = 0; 3'd1: z = pcin; 3'd2: z = p; 3'd3: z = cq; 3'd4: z = p; 3'd5: z = {{17{pcin[47]}}, pcin[47:17]}; 3'd6: z = {{17{p[47]}}, p[47:17]}; default: z = 0; endcase
    end
    wire        carry = csq == 0 ? ciq : 1'b0;
    wire [47:0] t = x + y + carry;
    wire [47:0] s = alq == 4'b0000 ? z + t : alq == 4'b0011 ? z - t : alq == 4'b0001 ? ~z + t : alq == 4'b0010 ? ~(z + t) : 48'bx;
    always @(posedge clk) begin
        if (rsta) begin a1r <= 0; a2r <= 0; end else begin if (cea1) a1r <= a0; if (cea2) a2r <= a1; end
        if (rstb) begin b1r <= 0; b2r <= 0; end else begin if (ceb1) b1r <= b0; if (ceb2) b2r <= b1; end
        if (rstc) cr <= 0; else if (cec) cr <= c;
        if (rstd) begin dr <= 0; adr <= 0; end else begin if (ced) dr <= d; if (cead) adr <= ad; end
        if (rstm) mr <= 0; else if (cem) mr <= m;
        if (rstp) pr <= 0; else if (cep) pr <= s;
        if (rstctrl) begin opr <= 0; csr <= 0; end else if (cectrl) begin opr <= opi; csr <= cs; end
        if (rstalumode) alr <= 0; else if (cealumode) alr <= ali;
        if (rstinmode) inr <= 0; else if (ceinmode) inr <= ini;
        if (rstallcarryin) cir <= 0; else if (cecarryin) cir <= cii;
    end
    assign p = PREG ? pr : s, pcout = p;
    assign acout = ACASC == 0 ? a0 : ACASC == 1 && AREG == 2 ? a1r : a2r, bcout = BCASC == 0 ? b0 : BCASC == 1 && BREG == 2 ? b1r : b2r;
endmodule
