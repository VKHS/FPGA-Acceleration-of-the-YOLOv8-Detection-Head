# 4 · Fixed point: every word from the feature map to the box

All integer versions (the ARM engine, the HLS C++, the Verilog and the Python reference) compute the same words. This chapter
defines them. The definition lives in [`y8head/quant.py`](../y8head/quant.py) and [`csrc/y8core.cpp`](../csrc/y8core.cpp).

<p align="center"><img src="../figures/diagrams/widths.png" width="100%"></p>

## 4.1 Two kinds of integers

**Activations are unsigned with a zero point.** A real activation $x$ is stored as

```math
q_x=\mathrm{clip}\!\left(\mathrm{round}(x/s_x)+z_x,\ 0,\ 2^A-1\right),\qquad x\approx s_x(q_x-z_x).
```

SiLU outputs lie between −0.278 and a maximum of 7 to 133, depending on the layer, so a signed format would waste nearly half of its codes. The zero
point $`z_x`$ is the code of 0; with it the small negative values cost only a few codes.

**Weights are signed and symmetric, with one scale per output channel:** $`w\approx s_{w,c}\,q_w`$ with $`|q_w|\le 2^{W-1}-1`$. The code −128 is never used.
Section 4.5 shows what this is good for.

One layer then computes, for output channel $c$,

```math
\mathrm{acc}_c=\sum q_w\,q_x+b_c,\qquad b_c=\mathrm{round}\!\left(\frac{\text{bias}_c}{s_{w,c}s_x}\right)-z_x\sum q_w .
```

The second part of $`b_c`$ removes the zero point once and for all: the hardware multiplies plain codes and never sees $`z_x`$, except at the
border of the map, where a missing pixel has the value 0 and therefore the code $`z_x`$.

## 4.2 Choosing the scales

* **Activation scales** come from 128 photographs of VOC2007 *trainval*, which no evaluation in this repository uses. For every
  precision the scale minimises the squared error on a sample of the values. It usually clips the largest ones: the second hidden layer of the class
  branch reaches 133, but a step wide enough for such outliers would blur all other values.
* **Weight scales** are searched per channel among 36 candidates. The error of a weight counts in proportion to the energy of
  the input channel it multiplies, since errors on quiet channels do not matter.
* **Bias correction.** Rounded weights have a small average error, which shifts the output of a channel by a constant. The
  constant is known (mean weight error × mean input) and is folded into the bias [10]. At 8 bits this changes nothing; at 4 bits it
  is worth 0.2 to 0.3 points of AP (Section 8.8).

There is no training and no fine-tuning anywhere in this repository: the accuracies are those of the published weights.

## 4.3 Back to a small number

The accumulator has to become an 8-bit code of the next layer. Going there directly would need a division and a SiLU. Both
collapse into a multiplication, a shift and a table:

<p align="center"><img src="../figures/diagrams/arithmetic.png" width="100%"></p>

```math
t=\left(\mathrm{acc}\cdot m+2^{\,r-1}\right)\gg r,\qquad q_y=\mathrm{table}\left[\mathrm{clip}(t,-1024,1023)+1024\right].
```

The real factor $`s_{w,c}s_x/s_t`$ is written as $m\cdot2^{-r}$ with a 16-bit multiplier $m\in[2^{15},2^{16})$ and a shift $r$ between 16 and 31, for each
channel. With a 25-bit accumulator and an 18-bit port for $m$ this fits one DSP48E1, whose third input adds the
rounding constant.

The table replaces SiLU *and* the scaling to the output code. Its address has 11 bits, so that the
table is finer than the codes that it returns: the error stays close to that of rounding alone, as the right plot shows. With 8-bit
addresses the largest error would be more than three times as large. One table of 2,048 bytes fills exactly one RAMB18.

The last layer of a branch has no activation function. Its result stays a signed logit with a fixed binary point:

| logit | word | step | range | why |
|---|---|---|---|---|
| class | 8 bit | 1/16 | ±8 | scores from 0.0003 to 0.9996; one threshold for all scales |
| box | 10 bit | 1/16 | ±32 | box logits reach 26; at ±16 one box in a hundred would be clipped |

Because both steps are powers of two and equal on all three scales, one exponential table and one threshold register are enough.

## 4.4 Accumulators that cannot overflow

How many bits does a sum of up to 2,304 products need? Multiplying the worst cases gives $2304\cdot127\cdot255<2^{27}$. But the weights are known, so a
tighter bound can be proven: with $`q_x\in[0,255]`$ every partial sum, in any order, lies between $`255\sum_{q_w<0}q_w`$ and
$`255\sum_{q_w>0}q_w`$. Over all 63 layers the largest value is 8,260,470, in the first class layer on P5. It needs 24 bits with its sign.
The accumulator has 25, the width of the DSP48E1 multiplier port, and no overflow logic
([`experiments/accumulator_bounds.py`](../experiments/accumulator_bounds.py)).

## 4.5 Two products in one DSP slice

A DSP48E1 multiplies 25 by 18 bits. An 8-bit product uses a fraction of it. Two products that share a factor can be packed:

```math
(w_1\cdot2^{17}+w_0)\cdot x=w_1x\cdot2^{17}+w_0x.
```

<p align="center"><img src="../figures/diagrams/dsp_packing.png" width="100%"></p>

The shared factor is the activation: one input value is multiplied by the weights of two different output channels at the same time. Three details decide
whether this works:

1. **The 25-bit port.** $`w_1\cdot2^{17}+w_0`$ lies within ±16,646,271 if $`|w|\le127`$, just below $2^{24}$. With $w=-128$ it would leave the port.
   This is why the code −128 is excluded. The sum is formed by the pre-adder inside the slice, without any LUT.
2. **Room to add.** The lower field has 17 bits and one product needs 16, so the cascade can add *two* packed products before the field overflows:
   $2\cdot127\cdot255=64{,}770<2^{16}$. The array uses slices in pairs, and only one 35-bit word per four products leaves the DSP column.
3. **The borrow.** If the lower field is negative, it has borrowed 1 from the upper one. Bit 16 of the result says so, and adding it repairs the upper
   field. Instead of correcting 36 fields per output, the adder tree counts the 36 borrow bits and adds the count once.

Packing is exact. [`tests/test_arithmetic.py`](../tests/test_arithmetic.py) checks all $255\times255\times256$ combinations of a single slice and the limits
of the pair.

Could more products fit? With 4-bit weights the fields would shrink to 12 bits plus a guard bit, and three products need a first port of at least 28 bits.
The DSP48E1 has 25. So on this chip low-precision weights do **not** increase the number of exact products per DSP slice with 8-bit activations;
they pay off only in multipliers made of LUTs (Section 5.6).

## 4.6 From logits to a corner

For one side of the box let $`M=\max_i z_i`$. The hardware computes

```math
e_i=\mathrm{round}\!\left(4095\cdot e^{-(M-z_i)/16}\right),\quad N=\sum_i i\,e_i,\quad D=\sum_i e_i,\quad
q=\left\lfloor\frac{2^{7}N+D}{2D}\right\rfloor,
```

so that $q/64$ is the rounded softmax mean in cells with six fraction bits. Subtracting the maximum keeps the exponentials between 0 and 1, where 12 bits are plenty;
differences above 255 (a factor of $10^{-7}$) count as 255. $N$ needs only shifts and adds because $i<16$, and the division is a chain of ten
compare-and-subtract stages. The corner is

```math
x_1=\left((2c_x+1)\,2^{5}-q_\text{left}\right)\ll\text{scale},
```

a signed 16-bit number in steps of 1/8 pixel. Chapter 7 shows the unit at work on a real candidate.

---
[Contents](README.md) · previous: [3 · Processor only](03-processor-only.md) · next: [5 · Strategies for the logic](05-strategies.md)
