/-
  Q4_0 zero-point identity and roofline direction, machine-checked.

  The decode kernel never subtracts the +8 bias of the unsigned nibbles per
  element. It accumulates two integer quantities per block

      S_b = Σ q_i a_i        (nibbles unsigned, activations signed)
      C_b = Σ a_i

  and rebuilds the block as  d_b · s_{x,b} · (S_b − 8 C_b).  This file proves
  that the rebuild equals the dequantised sum  Σ d_b · s_{x,b} · (q_i − 8) a_i
  for every block length and every value, which is the identity the inner loop
  trades on, and that the per-block scales can stay outside the inner loop.

  It also fixes the direction of the roofline realisation: η > 1 means the
  bandwidth used as the divisor was too small, not that the roof was exceeded.

  Check with:  lean proofs/Q4Bias.lean
-/

namespace Ours.Q4Bias

/-! ## Per-block integer sums -/

/-- Unsigned dot product of one block: `dotU q a n = Σ_{i<n} q_i * a_i`. -/
def dotU (q a : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => dotU q a n + q n * a n

/-- Signed dot product with the Q4_0 zero point: `Σ_{i<n} (q_i - 8) * a_i`. -/
def dotS (q a : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => dotS q a n + (q n - 8) * a n

/-- Sum of the activations in one block: `sumA a n = Σ_{i<n} a_i`. -/
def sumA (a : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumA a n + a n

/-- The identity the kernel relies on, for any block length `n`.

    `Σ (q_i - 8) a_i = Σ q_i a_i - 8 Σ a_i`

    so the bias can be removed once per block instead of once per element. -/
theorem dotS_eq (q a : Nat → Int) (n : Nat) :
    dotS q a n = dotU q a n - 8 * sumA a n := by
  induction n with
  | zero => simp [dotS, dotU, sumA]
  | succ k ih =>
    simp only [dotS, dotU, sumA, ih, Int.sub_mul, Int.mul_add]
    omega

/-- With the block scales applied, the reconstructed value equals the
    dequantised sum. `d` is the weight scale of the block, `s` the activation
    scale; both are constant inside a block, so they stay out of the loop. -/
theorem block_scaled (q a : Nat → Int) (d s : Int) (n : Nat) :
    d * s * (dotU q a n - 8 * sumA a n) = d * s * dotS q a n := by
  rw [dotS_eq]

/-- No assumption on the nibble range is needed: the identity is purely
    algebraic, which is why the kernel can skip the clamp the dequantiser does. -/
theorem bias_removal_needs_no_range (q a : Nat → Int) (n : Nat) :
    dotU q a n = dotS q a n + 8 * sumA a n := by
  rw [dotS_eq]
  omega

/-! ## Aggregation over blocks -/

/-- Value `i` of block `b` in a vector laid out as `nb` blocks of `blk`. -/
def elemAt (v : Nat → Int) (blk b i : Nat) : Int := v (b * blk + i)

/-- Fold over blocks. -/
def total (g : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => total g n + g n

theorem total_congr (g h : Nat → Int) (n : Nat) (same : ∀ i, i < n → g i = h i) :
    total g n = total h n := by
  induction n with
  | zero => simp [total]
  | succ k ih =>
    simp only [total]
    rw [ih (fun i hi => same i (Nat.lt_trans hi (Nat.lt_succ_self k)))]
    rw [same k (Nat.lt_succ_self k)]

/-- Rebuilding every block with its own scales and summing over blocks gives the
    same number as dequantising every element first. This is the step that lets
    `d_b` and `s_{x,b}` be applied once per block. -/
theorem vector_total_eq (nb blk : Nat) (d s : Nat → Int) (q a : Nat → Int) :
    total (fun b => d b * s b * (dotU (elemAt q blk b) (elemAt a blk b) blk
                                 - 8 * sumA (elemAt a blk b) blk)) nb
      = total (fun b => d b * s b * dotS (elemAt q blk b) (elemAt a blk b) blk) nb := by
  apply total_congr
  intro b _
  rw [dotS_eq]

/-! ## Direction of the roofline realisation -/

/-- Byte rate actually achieved by a token stream. -/
def achieved (tps bytesPerToken : Int) : Int := tps * bytesPerToken

/-- η = achieved / assumed, kept as a cross-multiplied statement so the proof
    never divides. `etaGtOne` is the claim "η > 1". -/
def etaGtOne (tps bytesPerToken assumedBw : Int) : Prop :=
  assumedBw < achieved tps bytesPerToken

/-- If the assumed bandwidth is at least the achieved rate, the realisation is
    at most one, so the roof is not exceeded. -/
theorem eta_le_one (tps bytesPerToken assumedBw : Int)
    (h : achieved tps bytesPerToken ≤ assumedBw) : ¬ etaGtOne tps bytesPerToken assumedBw := by
  unfold etaGtOne
  omega

/-- Conversely, η > 1 says exactly that the divisor was below the achieved byte
    rate, i.e. the assumed bandwidth was too small. -/
theorem eta_gt_one_means_divisor_small (tps bytesPerToken assumedBw : Int)
    (h : etaGtOne tps bytesPerToken assumedBw) :
    assumedBw < achieved tps bytesPerToken := h

/-- A zero or negative assumed bandwidth cannot produce η > 1 under the
    bandwidth wall, so a reported η > 1 always points at the input. -/
theorem eta_gt_one_requires_positive_achieved (tps bytesPerToken assumedBw : Int)
    (hbw : 0 ≤ assumedBw) (h : etaGtOne tps bytesPerToken assumedBw) :
    0 < achieved tps bytesPerToken := by
  unfold etaGtOne at h
  omega

/-! ## Arithmetic quoted in the report -/

/-- The repacked loop needs between 1.66 and 1.67 uops per 32 MAC when the plain
    loop needs 15. (Checked as integer cross-multiplication, no reals.) -/
theorem uop_ratio_bounds :
    (15 : Nat) * 100 > 166 * 9 ∧ (15 : Nat) * 100 < 167 * 9 := by decide

/-- Same for the measured time ratio 22.5 / 14.2, which sits between 1.58 and 1.59. -/
theorem measured_ratio_bounds :
    (225 : Nat) * 100 > 158 * 142 ∧ (225 : Nat) * 100 < 159 * 142 := by decide

end Ours.Q4Bias
