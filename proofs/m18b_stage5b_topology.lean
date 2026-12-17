/-
  Milestone M18B-R12: Formal Lean 4.36.0 + Mathlib4 Verification of Stage 5B
  Oriented Membrane-Isoform Topology, Conservation, Decoy-Discounted Availability,
  S_K Permutation Invariance, and Full-Denominator Abstention Accounting.

  Contract references:
    - docs/milestones/M18B-stage5b-secondary.md (Section 4)
    - src/read2iso/stage5/membrane_topology.pyi

  Soundness invariants:
    - All theorems completely proved with standard Lean axioms only
      (`[propext, Classical.choice, Quot.sound]`).
    - All subtractions over `ℝ` or `ℤ` (no truncating `Nat` subtraction).
    - All denominators guarded by explicit positivity / non-zero proofs.
-/

import Mathlib.Tactic

namespace Read2Iso.Stage5B.Topology

/-!
## 1. TM-Parity Orientation Involution & Polarity Flip (`phi_orient`)

For N-terminal polarity `sigma0 ∈ {-1, +1}` (`+1` = Type I / N-out, `-1` = Type II
signal-anchor / N-in) and `n : ℕ` complete N-terminal TM helices preceding a residue,
the membrane-side orientation is `phi_orient sigma0 n = sigma0 * (-1)^n ∈ {-1, +1}`
(`+1` = extracellular EC, `-1` = intracellular IC).
-/

/-- Exact N-terminal transmembrane-helix parity orientation `sigma0 * (-1)^n`. -/
def phi_orient (sigma0 : ℤ) (n : ℕ) : ℤ :=
  sigma0 * (-1 : ℤ) ^ n

/-- Zero preceding TM helices preserves the N-terminal polarity `sigma0`. -/
theorem phi_orient_zero (sigma0 : ℤ) :
    phi_orient sigma0 0 = sigma0 := by
  simp [phi_orient]

/-- Negating the N-terminal polarity (`Type I <-> Type II`) negates `phi_orient`. -/
theorem phi_orient_neg_sigma0 (sigma0 : ℤ) (n : ℕ) :
    phi_orient (-sigma0) n = -phi_orient sigma0 n := by
  unfold phi_orient
  ring

/-- Odd single-helix TM shift flips extracellular/intracellular polarity (`EC <-> IC`). -/
theorem phi_orient_succ (sigma0 : ℤ) (n : ℕ) :
    phi_orient sigma0 (n + 1) = -phi_orient sigma0 n := by
  unfold phi_orient
  rw [pow_succ]
  ring

/-- Two-helix (even) TM shift preserves extracellular/intracellular polarity. -/
theorem phi_orient_add_two (sigma0 : ℤ) (n : ℕ) :
    phi_orient sigma0 (n + 2) = phi_orient sigma0 n := by
  unfold phi_orient
  rw [pow_add]
  norm_num

/-- Arbitrary even TM-helix shift `2 * k` preserves polarity. -/
theorem phi_orient_add_even (sigma0 : ℤ) (n k : ℕ) :
    phi_orient sigma0 (n + 2 * k) = phi_orient sigma0 n := by
  unfold phi_orient
  rw [pow_add, pow_mul]
  norm_num

/-- Arbitrary odd TM-helix shift `2 * k + 1` inverts polarity. -/
theorem phi_orient_add_odd (sigma0 : ℤ) (n k : ℕ) :
    phi_orient sigma0 (n + (2 * k + 1)) = -phi_orient sigma0 n := by
  unfold phi_orient
  rw [pow_add, pow_succ, pow_mul]
  norm_num

/-- Closure in `{-1, +1}`: valid N-terminal polarity maps exclusively to `1` or `-1`. -/
theorem phi_orient_mem_pm_one (sigma0 : ℤ) (n : ℕ) (h0 : sigma0 = 1 ∨ sigma0 = -1) :
    phi_orient sigma0 n = 1 ∨ phi_orient sigma0 n = -1 := by
  induction n with
  | zero =>
    simpa [phi_orient] using h0
  | succ m ih =>
    rw [phi_orient_succ]
    rcases ih with h1 | h2
    · right
      omega
    · left
      omega

/-- Applying the same `n`-helix parity orientation twice is an exact involution. -/
theorem phi_orient_involution (sigma0 : ℤ) (n : ℕ) :
    phi_orient (phi_orient sigma0 n) n = sigma0 := by
  unfold phi_orient
  rw [mul_assoc, ← pow_add, ← two_mul, pow_mul]
  norm_num

/-- Unit-square invariant: `(phi_orient sigma0 n)^2 = 1` for `sigma0 ∈ {-1, +1}`. -/
theorem phi_orient_sq_eq_one (sigma0 : ℤ) (n : ℕ) (h0 : sigma0 = 1 ∨ sigma0 = -1) :
    (phi_orient sigma0 n) ^ 2 = 1 := by
  rcases phi_orient_mem_pm_one sigma0 n h0 with h1 | h2
  · rw [h1]
    norm_num
  · rw [h2]
    norm_num

/-!
## 2. Simplex Bounds, Strict Disjointness, & Exact Mass Conservation over `Fin K`

For each isoform `k : Fin K`:
  - `e_surf_iso a q_fold f_ec = a * q_fold * f_ec`
  - `d_sol_iso a s f_decoy = (1 - a) * s * f_decoy`
  - `r_hidden_iso a q_fold f_ec s f_decoy = 1 - e_surf_iso - d_sol_iso`
and gene-level simplex mixtures over proportions `pi : Fin K → ℝ` (`pi k ≥ 0`, `∑ k, pi k = 1`):
  - `E_surf = ∑ k, pi k * e_surf_iso ...`
  - `D_sol = ∑ k, pi k * d_sol_iso ...`
  - `R_hidden = ∑ k, pi k * r_hidden_iso ...`
-/

/-- Ectodomain folding factor `q_fold = 1 - r_ER` from ER-retention risk `r_ER ∈ [0, 1]`. -/
def q_fold_of_er (r_er : ℝ) : ℝ :=
  1 - r_er

theorem q_fold_of_er_bounds (r_er : ℝ) (h0 : 0 ≤ r_er) (h1 : r_er ≤ 1) :
    0 ≤ q_fold_of_er r_er ∧ q_fold_of_er r_er ≤ 1 := by
  unfold q_fold_of_er
  constructor <;> linarith

/-- Per-isoform expected extracellular surface presentation `e_{surf,k}`. -/
def e_surf_iso (a q_fold f_ec : ℝ) : ℝ :=
  a * q_fold * f_ec

/-- Per-isoform TM-less secreted soluble-decoy fraction `d_{sol,k}`. -/
def d_sol_iso (a s f_decoy : ℝ) : ℝ :=
  (1 - a) * s * f_decoy

/-- Per-isoform hidden/intracellular/ER-retained residual mass `r_{hidden,k}`. -/
def r_hidden_iso (a q_fold f_ec s f_decoy : ℝ) : ℝ :=
  1 - e_surf_iso a q_fold f_ec - d_sol_iso a s f_decoy

/-- Strict per-isoform disjointness: no isoform can be simultaneously surface-anchored and soluble-decoy. -/
theorem e_surf_iso_mul_d_sol_iso_eq_zero (a q_fold f_ec s f_decoy : ℝ)
    (ha : a = 0 ∨ a = 1) :
    e_surf_iso a q_fold f_ec * d_sol_iso a s f_decoy = 0 := by
  rcases ha with rfl | rfl <;> simp [e_surf_iso, d_sol_iso]

/-- Per-isoform surface presentation lies in `[0, 1]`. -/
theorem e_surf_iso_bounds (a q_fold f_ec : ℝ)
    (ha : a = 0 ∨ a = 1)
    (hq : 0 ≤ q_fold ∧ q_fold ≤ 1)
    (hf : 0 ≤ f_ec ∧ f_ec ≤ 1) :
    0 ≤ e_surf_iso a q_fold f_ec ∧ e_surf_iso a q_fold f_ec ≤ 1 := by
  rcases ha with rfl | rfl
  · simp [e_surf_iso]
  · unfold e_surf_iso
    constructor <;> nlinarith

/-- Per-isoform soluble-decoy fraction lies in `[0, 1]`. -/
theorem d_sol_iso_bounds (a s f_decoy : ℝ)
    (ha : a = 0 ∨ a = 1)
    (hs : s = 0 ∨ s = 1)
    (hd : 0 ≤ f_decoy ∧ f_decoy ≤ 1) :
    0 ≤ d_sol_iso a s f_decoy ∧ d_sol_iso a s f_decoy ≤ 1 := by
  rcases ha with rfl | rfl <;> rcases hs with rfl | rfl
  · simp [d_sol_iso]
  · unfold d_sol_iso
    constructor <;> linarith
  · simp [d_sol_iso]
  · simp [d_sol_iso]

/-- Per-isoform sum `e_surf_iso + d_sol_iso ≤ 1`. -/
theorem e_surf_iso_add_d_sol_iso_le_one (a q_fold f_ec s f_decoy : ℝ)
    (ha : a = 0 ∨ a = 1)
    (hs : s = 0 ∨ s = 1)
    (hq : 0 ≤ q_fold ∧ q_fold ≤ 1)
    (hf : 0 ≤ f_ec ∧ f_ec ≤ 1)
    (hd : 0 ≤ f_decoy ∧ f_decoy ≤ 1) :
    e_surf_iso a q_fold f_ec + d_sol_iso a s f_decoy ≤ 1 := by
  rcases ha with rfl | rfl
  · have h_d := (d_sol_iso_bounds 0 s f_decoy (Or.inl rfl) hs hd).2
    simp [e_surf_iso] at h_d ⊢
    exact h_d
  · have h_e := (e_surf_iso_bounds 1 q_fold f_ec (Or.inr rfl) hq hf).2
    simp [d_sol_iso]
    exact h_e

/-- Per-isoform hidden residual mass lies in `[0, 1]`. -/
theorem r_hidden_iso_bounds (a q_fold f_ec s f_decoy : ℝ)
    (ha : a = 0 ∨ a = 1)
    (hs : s = 0 ∨ s = 1)
    (hq : 0 ≤ q_fold ∧ q_fold ≤ 1)
    (hf : 0 ≤ f_ec ∧ f_ec ≤ 1)
    (hd : 0 ≤ f_decoy ∧ f_decoy ≤ 1) :
    0 ≤ r_hidden_iso a q_fold f_ec s f_decoy ∧ r_hidden_iso a q_fold f_ec s f_decoy ≤ 1 := by
  have he := (e_surf_iso_bounds a q_fold f_ec ha hq hf).1
  have hd_nonneg := (d_sol_iso_bounds a s f_decoy ha hs hd).1
  have hsum := e_surf_iso_add_d_sol_iso_le_one a q_fold f_ec s f_decoy ha hs hq hf hd
  unfold r_hidden_iso
  constructor <;> linarith

/-- Exact per-isoform mass conservation `e_surf_iso + d_sol_iso + r_hidden_iso = 1`. -/
theorem isoform_mass_conservation (a q_fold f_ec s f_decoy : ℝ) :
    e_surf_iso a q_fold f_ec + d_sol_iso a s f_decoy + r_hidden_iso a q_fold f_ec s f_decoy = 1 := by
  unfold r_hidden_iso
  ring

/-- Gene-level expected extracellular surface presentation `E_surf(pi)`. -/
def E_surf {K : ℕ} (pi a q_fold f_ec : Fin K → ℝ) : ℝ :=
  ∑ k : Fin K, pi k * e_surf_iso (a k) (q_fold k) (f_ec k)

/-- Gene-level soluble-decoy mass `D_sol(pi)`. -/
def D_sol {K : ℕ} (pi a s f_decoy : Fin K → ℝ) : ℝ :=
  ∑ k : Fin K, pi k * d_sol_iso (a k) (s k) (f_decoy k)

/-- Gene-level hidden/intracellular residual mass `R_hidden(pi)`. -/
def R_hidden {K : ℕ} (pi a q_fold f_ec s f_decoy : Fin K → ℝ) : ℝ :=
  ∑ k : Fin K, pi k * r_hidden_iso (a k) (q_fold k) (f_ec k) (s k) (f_decoy k)

/-- Simplex bounds `0 ≤ E_surf(pi) ≤ 1`. -/
theorem E_surf_bounds {K : ℕ} (pi a q_fold f_ec : Fin K → ℝ)
    (h_pi_nonneg : ∀ k, 0 ≤ pi k)
    (h_pi_sum : ∑ k : Fin K, pi k = 1)
    (h_a : ∀ k, a k = 0 ∨ a k = 1)
    (h_q : ∀ k, 0 ≤ q_fold k ∧ q_fold k ≤ 1)
    (h_f : ∀ k, 0 ≤ f_ec k ∧ f_ec k ≤ 1) :
    0 ≤ E_surf pi a q_fold f_ec ∧ E_surf pi a q_fold f_ec ≤ 1 := by
  unfold E_surf
  constructor
  · apply Finset.sum_nonneg
    intro k _
    exact mul_nonneg (h_pi_nonneg k) (e_surf_iso_bounds (a k) (q_fold k) (f_ec k) (h_a k) (h_q k) (h_f k)).1
  · calc
      ∑ k : Fin K, pi k * e_surf_iso (a k) (q_fold k) (f_ec k)
          ≤ ∑ k : Fin K, pi k * 1 := by
            apply Finset.sum_le_sum
            intro k _
            exact mul_le_mul_of_nonneg_left
              (e_surf_iso_bounds (a k) (q_fold k) (f_ec k) (h_a k) (h_q k) (h_f k)).2
              (h_pi_nonneg k)
      _ = ∑ k : Fin K, pi k := by simp
      _ = 1 := h_pi_sum

/-- Simplex bounds `0 ≤ D_sol(pi) ≤ 1`. -/
theorem D_sol_bounds {K : ℕ} (pi a s f_decoy : Fin K → ℝ)
    (h_pi_nonneg : ∀ k, 0 ≤ pi k)
    (h_pi_sum : ∑ k : Fin K, pi k = 1)
    (h_a : ∀ k, a k = 0 ∨ a k = 1)
    (h_s : ∀ k, s k = 0 ∨ s k = 1)
    (h_d : ∀ k, 0 ≤ f_decoy k ∧ f_decoy k ≤ 1) :
    0 ≤ D_sol pi a s f_decoy ∧ D_sol pi a s f_decoy ≤ 1 := by
  unfold D_sol
  constructor
  · apply Finset.sum_nonneg
    intro k _
    exact mul_nonneg (h_pi_nonneg k) (d_sol_iso_bounds (a k) (s k) (f_decoy k) (h_a k) (h_s k) (h_d k)).1
  · calc
      ∑ k : Fin K, pi k * d_sol_iso (a k) (s k) (f_decoy k)
          ≤ ∑ k : Fin K, pi k * 1 := by
            apply Finset.sum_le_sum
            intro k _
            exact mul_le_mul_of_nonneg_left
              (d_sol_iso_bounds (a k) (s k) (f_decoy k) (h_a k) (h_s k) (h_d k)).2
              (h_pi_nonneg k)
      _ = ∑ k : Fin K, pi k := by simp
      _ = 1 := h_pi_sum

/-- Joint simplex upper bound `E_surf(pi) + D_sol(pi) ≤ 1`. -/
theorem E_surf_add_D_sol_le_one {K : ℕ} (pi a q_fold f_ec s f_decoy : Fin K → ℝ)
    (h_pi_nonneg : ∀ k, 0 ≤ pi k)
    (h_pi_sum : ∑ k : Fin K, pi k = 1)
    (h_a : ∀ k, a k = 0 ∨ a k = 1)
    (h_s : ∀ k, s k = 0 ∨ s k = 1)
    (h_q : ∀ k, 0 ≤ q_fold k ∧ q_fold k ≤ 1)
    (h_f : ∀ k, 0 ≤ f_ec k ∧ f_ec k ≤ 1)
    (h_d : ∀ k, 0 ≤ f_decoy k ∧ f_decoy k ≤ 1) :
    E_surf pi a q_fold f_ec + D_sol pi a s f_decoy ≤ 1 := by
  unfold E_surf D_sol
  rw [← Finset.sum_add_distrib]
  calc
    ∑ k : Fin K, (pi k * e_surf_iso (a k) (q_fold k) (f_ec k) + pi k * d_sol_iso (a k) (s k) (f_decoy k))
        = ∑ k : Fin K, pi k * (e_surf_iso (a k) (q_fold k) (f_ec k) + d_sol_iso (a k) (s k) (f_decoy k)) := by
          apply Finset.sum_congr rfl
          intro k _
          ring
    _ ≤ ∑ k : Fin K, pi k * 1 := by
          apply Finset.sum_le_sum
          intro k _
          exact mul_le_mul_of_nonneg_left
            (e_surf_iso_add_d_sol_iso_le_one (a k) (q_fold k) (f_ec k) (s k) (f_decoy k)
              (h_a k) (h_s k) (h_q k) (h_f k) (h_d k))
            (h_pi_nonneg k)
    _ = ∑ k : Fin K, pi k := by simp
    _ = 1 := h_pi_sum

/-- Simplex bounds `0 ≤ R_hidden(pi) ≤ 1`. -/
theorem R_hidden_bounds {K : ℕ} (pi a q_fold f_ec s f_decoy : Fin K → ℝ)
    (h_pi_nonneg : ∀ k, 0 ≤ pi k)
    (h_pi_sum : ∑ k : Fin K, pi k = 1)
    (h_a : ∀ k, a k = 0 ∨ a k = 1)
    (h_s : ∀ k, s k = 0 ∨ s k = 1)
    (h_q : ∀ k, 0 ≤ q_fold k ∧ q_fold k ≤ 1)
    (h_f : ∀ k, 0 ≤ f_ec k ∧ f_ec k ≤ 1)
    (h_d : ∀ k, 0 ≤ f_decoy k ∧ f_decoy k ≤ 1) :
    0 ≤ R_hidden pi a q_fold f_ec s f_decoy ∧ R_hidden pi a q_fold f_ec s f_decoy ≤ 1 := by
  unfold R_hidden
  constructor
  · apply Finset.sum_nonneg
    intro k _
    exact mul_nonneg (h_pi_nonneg k)
      (r_hidden_iso_bounds (a k) (q_fold k) (f_ec k) (s k) (f_decoy k)
        (h_a k) (h_s k) (h_q k) (h_f k) (h_d k)).1
  · calc
      ∑ k : Fin K, pi k * r_hidden_iso (a k) (q_fold k) (f_ec k) (s k) (f_decoy k)
          ≤ ∑ k : Fin K, pi k * 1 := by
            apply Finset.sum_le_sum
            intro k _
            exact mul_le_mul_of_nonneg_left
              (r_hidden_iso_bounds (a k) (q_fold k) (f_ec k) (s k) (f_decoy k)
                (h_a k) (h_s k) (h_q k) (h_f k) (h_d k)).2
              (h_pi_nonneg k)
      _ = ∑ k : Fin K, pi k := by simp
      _ = 1 := h_pi_sum

/-- Non-negativity of gene-level hidden residual mass `0 ≤ R_hidden(pi)`. -/
theorem R_hidden_nonneg {K : ℕ} (pi a q_fold f_ec s f_decoy : Fin K → ℝ)
    (h_pi_nonneg : ∀ k, 0 ≤ pi k)
    (h_pi_sum : ∑ k : Fin K, pi k = 1)
    (h_a : ∀ k, a k = 0 ∨ a k = 1)
    (h_s : ∀ k, s k = 0 ∨ s k = 1)
    (h_q : ∀ k, 0 ≤ q_fold k ∧ q_fold k ≤ 1)
    (h_f : ∀ k, 0 ≤ f_ec k ∧ f_ec k ≤ 1)
    (h_d : ∀ k, 0 ≤ f_decoy k ∧ f_decoy k ≤ 1) :
    0 ≤ R_hidden pi a q_fold f_ec s f_decoy :=
  (R_hidden_bounds pi a q_fold f_ec s f_decoy h_pi_nonneg h_pi_sum h_a h_s h_q h_f h_d).1

/-- Exact gene-level mass conservation: `E_surf(pi) + D_sol(pi) + R_hidden(pi) = 1`. -/
theorem gene_mass_conservation {K : ℕ} (pi a q_fold f_ec s f_decoy : Fin K → ℝ)
    (h_pi_sum : ∑ k : Fin K, pi k = 1) :
    E_surf pi a q_fold f_ec + D_sol pi a s f_decoy + R_hidden pi a q_fold f_ec s f_decoy = 1 := by
  unfold E_surf D_sol R_hidden
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  calc
    ∑ k : Fin K,
        (pi k * e_surf_iso (a k) (q_fold k) (f_ec k)
          + pi k * d_sol_iso (a k) (s k) (f_decoy k)
          + pi k * r_hidden_iso (a k) (q_fold k) (f_ec k) (s k) (f_decoy k))
        = ∑ k : Fin K, pi k := by
          apply Finset.sum_congr rfl
          intro k _
          unfold r_hidden_iso
          ring
    _ = 1 := h_pi_sum

/-- Equivalent characterization `R_hidden(pi) = 1 - E_surf(pi) - D_sol(pi)`. -/
theorem R_hidden_eq_one_sub {K : ℕ} (pi a q_fold f_ec s f_decoy : Fin K → ℝ)
    (h_pi_sum : ∑ k : Fin K, pi k = 1) :
    R_hidden pi a q_fold f_ec s f_decoy = 1 - E_surf pi a q_fold f_ec - D_sol pi a s f_decoy := by
  have h := gene_mass_conservation pi a q_fold f_ec s f_decoy h_pi_sum
  linarith

/-!
## 3. Decoy-Discounted Availability Monotonicity & Guarded-Denominator Bounds (`a_eff`)

`a_eff e d beta = e / (1 + beta * d)` with guarded denominator `1 + beta * d ≥ 1 > 0`
for `beta ≥ 0` and `d ≥ 0`.
-/

/-- Decoy-discounted effective surface binding availability `e / (1 + beta * d)`. -/
noncomputable def a_eff (e d beta : ℝ) : ℝ :=
  e / (1 + beta * d)

/-- Gene-level decoy-discounted availability `A_eff(pi; beta) = E_surf(pi) / (1 + beta * D_sol(pi))`. -/
noncomputable def A_eff {K : ℕ} (pi a q_fold f_ec s f_decoy : Fin K → ℝ) (beta : ℝ) : ℝ :=
  a_eff (E_surf pi a q_fold f_ec) (D_sol pi a s f_decoy) beta

/-- Guarded denominator lower bound `1 ≤ 1 + beta * d`. -/
theorem decoy_denom_ge_one (d beta : ℝ) (hbeta : 0 ≤ beta) (hd : 0 ≤ d) :
    1 ≤ 1 + beta * d := by
  nlinarith

/-- Guarded denominator strict positivity `0 < 1 + beta * d`. -/
theorem decoy_denom_pos (d beta : ℝ) (hbeta : 0 ≤ beta) (hd : 0 ≤ d) :
    0 < 1 + beta * d := by
  have h := decoy_denom_ge_one d beta hbeta hd
  linarith

/-- Guarded denominator non-zero witness `1 + beta * d ≠ 0`. -/
theorem decoy_denom_ne_zero (d beta : ℝ) (hbeta : 0 ≤ beta) (hd : 0 ≤ d) :
    1 + beta * d ≠ 0 :=
  ne_of_gt (decoy_denom_pos d beta hbeta hd)

/-- Zero decoy sink (`beta = 0`) recovers raw surface presentation `e`. -/
theorem a_eff_zero_beta (e d : ℝ) :
    a_eff e d 0 = e := by
  simp [a_eff]

/-- Zero soluble decoy (`d = 0`) recovers raw surface presentation `e`. -/
theorem a_eff_zero_decoy (e beta : ℝ) :
    a_eff e 0 beta = e := by
  simp [a_eff]

/-- Non-negativity: `0 ≤ a_eff e d beta`. -/
theorem a_eff_nonneg (e d beta : ℝ) (he : 0 ≤ e) (hd : 0 ≤ d) (hbeta : 0 ≤ beta) :
    0 ≤ a_eff e d beta := by
  unfold a_eff
  exact div_nonneg he (le_of_lt (decoy_denom_pos d beta hbeta hd))

/-- Decoy discounting never inflates surface presentation: `a_eff e d beta ≤ e`. -/
theorem a_eff_le_e (e d beta : ℝ) (he : 0 ≤ e) (hd : 0 ≤ d) (hbeta : 0 ≤ beta) :
    a_eff e d beta ≤ e := by
  unfold a_eff
  have hge : 1 ≤ 1 + beta * d := decoy_denom_ge_one d beta hbeta hd
  have hpos : 0 < 1 + beta * d := decoy_denom_pos d beta hbeta hd
  rw [div_le_iff₀ hpos]
  nlinarith

/-- Unit upper bound: `a_eff e d beta ≤ 1` whenever `e ∈ [0, 1]`. -/
theorem a_eff_le_one (e d beta : ℝ)
    (he0 : 0 ≤ e) (he1 : e ≤ 1) (hd : 0 ≤ d) (hbeta : 0 ≤ beta) :
    a_eff e d beta ≤ 1 :=
  le_trans (a_eff_le_e e d beta he0 hd hbeta) he1

/-- Monotone non-decreasing in surface presentation `e`. -/
theorem a_eff_mono_e (e1 e2 d beta : ℝ)
    (he : e1 ≤ e2) (hd : 0 ≤ d) (hbeta : 0 ≤ beta) :
    a_eff e1 d beta ≤ a_eff e2 d beta := by
  unfold a_eff
  exact div_le_div_of_nonneg_right he (le_of_lt (decoy_denom_pos d beta hbeta hd))

/-- Monotone non-increasing in soluble decoy mass `d`. -/
theorem a_eff_antitone_d (e d1 d2 beta : ℝ)
    (he : 0 ≤ e) (hd1 : 0 ≤ d1) (hd : d1 ≤ d2) (hbeta : 0 ≤ beta) :
    a_eff e d2 beta ≤ a_eff e d1 beta := by
  have hd2 : 0 ≤ d2 := le_trans hd1 hd
  have hpos1 : 0 < 1 + beta * d1 := decoy_denom_pos d1 beta hbeta hd1
  have hpos2 : 0 < 1 + beta * d2 := decoy_denom_pos d2 beta hbeta hd2
  have hle : 1 + beta * d1 ≤ 1 + beta * d2 := by nlinarith
  unfold a_eff
  rw [div_le_div_iff₀ hpos2 hpos1]
  exact mul_le_mul_of_nonneg_left hle he

/-- Monotone non-increasing in decoy sink coupling `beta`. -/
theorem a_eff_antitone_beta (e d beta1 beta2 : ℝ)
    (he : 0 ≤ e) (hd : 0 ≤ d) (hb1 : 0 ≤ beta1) (hb : beta1 ≤ beta2) :
    a_eff e d beta2 ≤ a_eff e d beta1 := by
  have hb2 : 0 ≤ beta2 := le_trans hb1 hb
  have hpos1 : 0 < 1 + beta1 * d := decoy_denom_pos d beta1 hb1 hd
  have hpos2 : 0 < 1 + beta2 * d := decoy_denom_pos d beta2 hb2 hd
  have hle : 1 + beta1 * d ≤ 1 + beta2 * d := by nlinarith
  unfold a_eff
  rw [div_le_div_iff₀ hpos2 hpos1]
  exact mul_le_mul_of_nonneg_left hle he

/-- Gene-level availability bounds `0 ≤ A_eff(pi; beta) ≤ E_surf(pi) ≤ 1`. -/
theorem A_eff_gene_bounds {K : ℕ} (pi a q_fold f_ec s f_decoy : Fin K → ℝ) (beta : ℝ)
    (h_pi_nonneg : ∀ k, 0 ≤ pi k)
    (h_pi_sum : ∑ k : Fin K, pi k = 1)
    (h_a : ∀ k, a k = 0 ∨ a k = 1)
    (h_s : ∀ k, s k = 0 ∨ s k = 1)
    (h_q : ∀ k, 0 ≤ q_fold k ∧ q_fold k ≤ 1)
    (h_f : ∀ k, 0 ≤ f_ec k ∧ f_ec k ≤ 1)
    (h_d : ∀ k, 0 ≤ f_decoy k ∧ f_decoy k ≤ 1)
    (hbeta : 0 ≤ beta) :
    0 ≤ A_eff pi a q_fold f_ec s f_decoy beta
      ∧ A_eff pi a q_fold f_ec s f_decoy beta ≤ E_surf pi a q_fold f_ec
      ∧ A_eff pi a q_fold f_ec s f_decoy beta ≤ 1 := by
  have hE := E_surf_bounds pi a q_fold f_ec h_pi_nonneg h_pi_sum h_a h_q h_f
  have hD := D_sol_bounds pi a s f_decoy h_pi_nonneg h_pi_sum h_a h_s h_d
  unfold A_eff
  exact ⟨a_eff_nonneg _ _ beta hE.1 hD.1 hbeta,
    a_eff_le_e _ _ beta hE.1 hD.1 hbeta,
    a_eff_le_one _ _ beta hE.1 hE.2 hD.1 hbeta⟩

/-!
## 4. `S_K` Isoform Permutation Invariance (`Equiv.Perm (Fin K)`)

Any permutation `σ : Equiv.Perm (Fin K)` re-indexing the `K` isoforms leaves
`E_surf`, `D_sol`, `R_hidden`, and `A_eff` strictly identical.
-/

/-- Simplex weight normalization is strictly invariant under any `σ ∈ S_K`. -/
theorem simplex_sum_perm_invariant {K : ℕ} (σ : Equiv.Perm (Fin K)) (pi : Fin K → ℝ) :
    ∑ k : Fin K, (pi ∘ σ) k = ∑ k : Fin K, pi k :=
  Equiv.sum_comp σ pi

/-- `E_surf` is strictly invariant under any isoform permutation `σ : Equiv.Perm (Fin K)`. -/
theorem E_surf_perm_invariant {K : ℕ} (σ : Equiv.Perm (Fin K))
    (pi a q_fold f_ec : Fin K → ℝ) :
    E_surf (pi ∘ σ) (a ∘ σ) (q_fold ∘ σ) (f_ec ∘ σ) =
      E_surf pi a q_fold f_ec := by
  unfold E_surf
  exact Equiv.sum_comp σ (fun k : Fin K => pi k * e_surf_iso (a k) (q_fold k) (f_ec k))

/-- `D_sol` is strictly invariant under any isoform permutation `σ : Equiv.Perm (Fin K)`. -/
theorem D_sol_perm_invariant {K : ℕ} (σ : Equiv.Perm (Fin K))
    (pi a s f_decoy : Fin K → ℝ) :
    D_sol (pi ∘ σ) (a ∘ σ) (s ∘ σ) (f_decoy ∘ σ) =
      D_sol pi a s f_decoy := by
  unfold D_sol
  exact Equiv.sum_comp σ (fun k : Fin K => pi k * d_sol_iso (a k) (s k) (f_decoy k))

/-- `R_hidden` is strictly invariant under any isoform permutation `σ : Equiv.Perm (Fin K)`. -/
theorem R_hidden_perm_invariant {K : ℕ} (σ : Equiv.Perm (Fin K))
    (pi a q_fold f_ec s f_decoy : Fin K → ℝ) :
    R_hidden (pi ∘ σ) (a ∘ σ) (q_fold ∘ σ) (f_ec ∘ σ) (s ∘ σ) (f_decoy ∘ σ) =
      R_hidden pi a q_fold f_ec s f_decoy := by
  unfold R_hidden
  exact Equiv.sum_comp σ
    (fun k : Fin K => pi k * r_hidden_iso (a k) (q_fold k) (f_ec k) (s k) (f_decoy k))

/-- `A_eff` is strictly invariant under any isoform permutation `σ : Equiv.Perm (Fin K)`. -/
theorem A_eff_perm_invariant {K : ℕ} (σ : Equiv.Perm (Fin K))
    (pi a q_fold f_ec s f_decoy : Fin K → ℝ) (beta : ℝ) :
    A_eff (pi ∘ σ) (a ∘ σ) (q_fold ∘ σ) (f_ec ∘ σ) (s ∘ σ) (f_decoy ∘ σ) beta =
      A_eff pi a q_fold f_ec s f_decoy beta := by
  unfold A_eff
  rw [E_surf_perm_invariant, D_sol_perm_invariant]

/-!
## 5. Full-Denominator Abstention Accounting & Zero-Silent-Zero-Fill Soundness

For nonnegative counts `n_modeled`, `n_gpi`, `n_unknown : ℝ` with guarded denominator
`n_total = n_modeled + n_gpi + n_unknown > 0`:
  - `0 ≤ coverage ≤ 1`
  - `0 ≤ abstention_rate ≤ 1`
  - `coverage + abstention_rate = 1`
And inductively over `AbstainStatus`, `GPI` and `UNKNOWN` map exclusively to
`abstained = true` (never `modeled`) and emit `none` (never silent `0.0`).
-/

/-- Full cohort denominator `n_total = n_modeled + n_gpi + n_unknown`. -/
def n_total (n_modeled n_gpi n_unknown : ℝ) : ℝ :=
  n_modeled + n_gpi + n_unknown

/-- Full-denominator modeled coverage fraction `n_modeled / n_total`. -/
noncomputable def coverage (n_modeled n_gpi n_unknown : ℝ) : ℝ :=
  n_modeled / n_total n_modeled n_gpi n_unknown

/-- Full-denominator abstention fraction `(n_gpi + n_unknown) / n_total`. -/
noncomputable def abstention_rate (n_modeled n_gpi n_unknown : ℝ) : ℝ :=
  (n_gpi + n_unknown) / n_total n_modeled n_gpi n_unknown

/-- Coverage bounds `0 ≤ coverage ≤ 1` under guarded positive denominator. -/
theorem coverage_bounds (n_modeled n_gpi n_unknown : ℝ)
    (hm : 0 ≤ n_modeled) (hg : 0 ≤ n_gpi) (hu : 0 ≤ n_unknown)
    (htot : 0 < n_total n_modeled n_gpi n_unknown) :
    0 ≤ coverage n_modeled n_gpi n_unknown ∧ coverage n_modeled n_gpi n_unknown ≤ 1 := by
  unfold coverage
  constructor
  · exact div_nonneg hm (le_of_lt htot)
  · rw [div_le_iff₀ htot]
    unfold n_total
    linarith

/-- Abstention-rate bounds `0 ≤ abstention_rate ≤ 1` under guarded positive denominator. -/
theorem abstention_rate_bounds (n_modeled n_gpi n_unknown : ℝ)
    (hm : 0 ≤ n_modeled) (hg : 0 ≤ n_gpi) (hu : 0 ≤ n_unknown)
    (htot : 0 < n_total n_modeled n_gpi n_unknown) :
    0 ≤ abstention_rate n_modeled n_gpi n_unknown ∧ abstention_rate n_modeled n_gpi n_unknown ≤ 1 := by
  unfold abstention_rate
  constructor
  · exact div_nonneg (by linarith) (le_of_lt htot)
  · rw [div_le_iff₀ htot]
    unfold n_total
    linarith

/-- Exact full-denominator conservation `coverage + abstention_rate = 1`. -/
theorem coverage_add_abstention_rate_eq_one (n_modeled n_gpi n_unknown : ℝ)
    (htot : 0 < n_total n_modeled n_gpi n_unknown) :
    coverage n_modeled n_gpi n_unknown + abstention_rate n_modeled n_gpi n_unknown = 1 := by
  have hne : n_total n_modeled n_gpi n_unknown ≠ 0 := ne_of_gt htot
  unfold coverage abstention_rate
  rw [← add_div]
  have hnum : n_modeled + (n_gpi + n_unknown) = n_total n_modeled n_gpi n_unknown := by
    unfold n_total
    ring
  rw [hnum, div_self hne]

set_option genCtorIdx false in
/-- Inductive Stage 5B target abstention status (`modeled`, `GPI`, `UNKNOWN`). -/
inductive AbstainStatus where
  | modeled : AbstainStatus
  | GPI : AbstainStatus
  | UNKNOWN : AbstainStatus

/-- Whether a target status is abstained (`GPI` or `UNKNOWN`). -/
def abstained : AbstainStatus → Bool
  | AbstainStatus.modeled => false
  | AbstainStatus.GPI => true
  | AbstainStatus.UNKNOWN => true

/-- Whether a target status is modeled (`modeled` only). -/
def modeled : AbstainStatus → Bool
  | AbstainStatus.modeled => true
  | AbstainStatus.GPI => false
  | AbstainStatus.UNKNOWN => false

/-- Deterministic Stage 5B abstention classifier from GPI-anchor and known-topology flags. -/
def classifyAbstainStatus (has_gpi_anchor topology_known : Bool) : AbstainStatus :=
  if has_gpi_anchor then
    AbstainStatus.GPI
  else if !topology_known then
    AbstainStatus.UNKNOWN
  else
    AbstainStatus.modeled

/-- Guarded score projection enforcing zero silent zero-fill (`none` whenever abstained). -/
def guardedScore (status : AbstainStatus) (raw_score : ℝ) : Option ℝ :=
  match status with
  | AbstainStatus.modeled => some raw_score
  | AbstainStatus.GPI => none
  | AbstainStatus.UNKNOWN => none

/-- Inductive soundness: `GPI` and `UNKNOWN` map exclusively to `abstained = true` and `modeled = false`. -/
theorem abstain_status_sound (s : AbstainStatus) :
    (s = AbstainStatus.GPI ∨ s = AbstainStatus.UNKNOWN) ↔ (abstained s = true ∧ modeled s = false) := by
  cases s
  · constructor
    · rintro (h | h) <;> exact Bool.noConfusion (congrArg modeled h)
    · rintro ⟨h, _⟩
      exact Bool.noConfusion h
  · exact ⟨fun _ => ⟨rfl, rfl⟩, fun _ => Or.inl rfl⟩
  · exact ⟨fun _ => ⟨rfl, rfl⟩, fun _ => Or.inr rfl⟩

/-- Explicit `GPI` abstention soundness (`abstained = true`, never `modeled`). -/
theorem gpi_maps_exclusively_to_abstained :
    abstained AbstainStatus.GPI = true ∧ modeled AbstainStatus.GPI = false := by
  simp [abstained, modeled]

/-- Explicit `UNKNOWN` abstention soundness (`abstained = true`, never `modeled`). -/
theorem unknown_maps_exclusively_to_abstained :
    abstained AbstainStatus.UNKNOWN = true ∧ modeled AbstainStatus.UNKNOWN = false := by
  simp [abstained, modeled]

/-- Dichotomy: every target status is either `abstained` or `modeled`, never both. -/
theorem abstain_status_dichotomy (s : AbstainStatus) :
    abstained s = !modeled s := by
  cases s <;> rfl

/-- Classifier soundness for GPI-anchored targets (e.g., `CD52`, `GPC3`): always `GPI` and abstained. -/
theorem classify_gpi_sound (topology_known : Bool) :
    classifyAbstainStatus true topology_known = AbstainStatus.GPI
      ∧ abstained (classifyAbstainStatus true topology_known) = true
      ∧ modeled (classifyAbstainStatus true topology_known) = false := by
  simp [classifyAbstainStatus, abstained, modeled]

/-- Classifier soundness for unknown-topology targets: always abstained, never `modeled`. -/
theorem classify_unknown_sound (has_gpi_anchor : Bool) :
    abstained (classifyAbstainStatus has_gpi_anchor false) = true
      ∧ modeled (classifyAbstainStatus has_gpi_anchor false) = false := by
  cases has_gpi_anchor <;> simp [classifyAbstainStatus, abstained, modeled]

/-- Zero-silent-zero-fill soundness: `GPI` and `UNKNOWN` emit `none`, never `some 0`. -/
theorem zero_silent_zero_fill_sound (s : AbstainStatus) (raw_score : ℝ)
    (h : s = AbstainStatus.GPI ∨ s = AbstainStatus.UNKNOWN) :
    guardedScore s raw_score = none ∧ guardedScore s raw_score ≠ some 0 := by
  rcases h with rfl | rfl <;> simp [guardedScore]

/-- Indicator `1` if a target status is `modeled`, else `0`. -/
def modeledIndicator : AbstainStatus → ℝ
  | AbstainStatus.modeled => 1
  | _ => 0

/-- Indicator `1` if a target status is `GPI`, else `0`. -/
def gpiIndicator : AbstainStatus → ℝ
  | AbstainStatus.GPI => 1
  | _ => 0

/-- Indicator `1` if a target status is `UNKNOWN`, else `0`. -/
def unknownIndicator : AbstainStatus → ℝ
  | AbstainStatus.UNKNOWN => 1
  | _ => 0

/-- Real-valued count of modeled targets in a finite cohort `Fin N`. -/
def modeledCount {N : ℕ} (status : Fin N → AbstainStatus) : ℝ :=
  ∑ i : Fin N, modeledIndicator (status i)

/-- Real-valued count of `GPI`-abstained targets in a finite cohort `Fin N`. -/
def gpiCount {N : ℕ} (status : Fin N → AbstainStatus) : ℝ :=
  ∑ i : Fin N, gpiIndicator (status i)

/-- Real-valued count of `UNKNOWN`-abstained targets in a finite cohort `Fin N`. -/
def unknownCount {N : ℕ} (status : Fin N → AbstainStatus) : ℝ :=
  ∑ i : Fin N, unknownIndicator (status i)

/-- Cohort modeled count is non-negative. -/
theorem modeledCount_nonneg {N : ℕ} (status : Fin N → AbstainStatus) :
    0 ≤ modeledCount status := by
  unfold modeledCount
  apply Finset.sum_nonneg
  intro i _
  cases status i <;> norm_num [modeledIndicator]

/-- Cohort `GPI`-abstained count is non-negative. -/
theorem gpiCount_nonneg {N : ℕ} (status : Fin N → AbstainStatus) :
    0 ≤ gpiCount status := by
  unfold gpiCount
  apply Finset.sum_nonneg
  intro i _
  cases status i <;> norm_num [gpiIndicator]

/-- Cohort `UNKNOWN`-abstained count is non-negative. -/
theorem unknownCount_nonneg {N : ℕ} (status : Fin N → AbstainStatus) :
    0 ≤ unknownCount status := by
  unfold unknownCount
  apply Finset.sum_nonneg
  intro i _
  cases status i <;> norm_num [unknownIndicator]

/-- Cohort partition identity: `n_modeled + n_gpi + n_unknown = N` over any `Fin N` cohort. -/
theorem cohort_total_eq_card {N : ℕ} (status : Fin N → AbstainStatus) :
    n_total (modeledCount status) (gpiCount status) (unknownCount status) = (N : ℝ) := by
  unfold n_total modeledCount gpiCount unknownCount
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  have hpoint :
      ∀ i : Fin N,
        modeledIndicator (status i) + gpiIndicator (status i) + unknownIndicator (status i) = 1 := by
    intro i
    cases status i <;> norm_num [modeledIndicator, gpiIndicator, unknownIndicator]
  calc
    ∑ i : Fin N,
        (modeledIndicator (status i) + gpiIndicator (status i) + unknownIndicator (status i))
        = ∑ _i : Fin N, (1 : ℝ) := by
          apply Finset.sum_congr rfl
          intro i _
          exact hpoint i
    _ = (N : ℝ) := by simp

/-- End-to-end finite-cohort full-denominator abstention accounting for any non-empty cohort (`N > 0`). -/
theorem cohort_abstention_accounting_sound {N : ℕ} (hN : 0 < N)
    (status : Fin N → AbstainStatus) :
    let nm := modeledCount status
    let ng := gpiCount status
    let nu := unknownCount status
    0 ≤ coverage nm ng nu
      ∧ coverage nm ng nu ≤ 1
      ∧ 0 ≤ abstention_rate nm ng nu
      ∧ abstention_rate nm ng nu ≤ 1
      ∧ coverage nm ng nu + abstention_rate nm ng nu = 1 := by
  dsimp only
  have htot : 0 < n_total (modeledCount status) (gpiCount status) (unknownCount status) := by
    rw [cohort_total_eq_card]
    exact Nat.cast_pos.mpr hN
  have hm := modeledCount_nonneg status
  have hg := gpiCount_nonneg status
  have hu := unknownCount_nonneg status
  have hcov := coverage_bounds _ _ _ hm hg hu htot
  have habs := abstention_rate_bounds _ _ _ hm hg hu htot
  have hsum := coverage_add_abstention_rate_eq_one _ _ _ htot
  exact ⟨hcov.1, hcov.2, habs.1, habs.2, hsum⟩

end Read2Iso.Stage5B.Topology
