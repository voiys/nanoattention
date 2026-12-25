import Std

/-!
Formal integer, bloom-filter, spill fail-closed, episodic span-geometry, and
LoRA packing certificates for the CLS O(1) KV-cache plan (`src/mega/cls/plan.zig`).
Uses Lean 4 Std only: zero `sorry`, zero `admit`, zero `native_decide`, zero
custom axioms.
-/
namespace Cls

def defaultBudgetBytes : Nat := 32 * 1024 * 1024
def bloomBytes : Nat := 128
def bloomBits : Nat := 1024
def bloomK : Nat := 4
def bloomSatMaxPopcount : Nat := 512
def maxEpisodicSpans : Nat := 48
def defaultMaxHippoTokens : Nat := 1536
def loraHeaderBytes : Nat := 8
def u32Max : Nat := 2^32 - 1

inductive SpillStatus where
  | within_capacity
  | noise_shed
  | capacity_exceeded
  deriving DecidableEq, Repr

def SpillStatus.code : SpillStatus → Nat
  | .within_capacity => 0
  | .noise_shed => 1
  | .capacity_exceeded => 2

def spillStatusTable : List (String × Nat) :=
  [ ("within_capacity", SpillStatus.within_capacity.code),
    ("noise_shed", SpillStatus.noise_shed.code),
    ("capacity_exceeded", SpillStatus.capacity_exceeded.code) ]

inductive SpillReason where
  | none
  | noise_dominated_clean
  | bloom_saturated_global
  | evicted_symbol_bloom_hit
  | unindexed_or_untargeted_eviction
  | catastrophic_overflow_fuse
  deriving DecidableEq, Repr

def SpillReason.code : SpillReason → Nat
  | .none => 0
  | .noise_dominated_clean => 1
  | .bloom_saturated_global => 2
  | .evicted_symbol_bloom_hit => 3
  | .unindexed_or_untargeted_eviction => 4
  | .catastrophic_overflow_fuse => 5

def spillReasonTable : List (String × Nat) :=
  [ ("none", SpillReason.none.code),
    ("noise_dominated_clean", SpillReason.noise_dominated_clean.code),
    ("bloom_saturated_global", SpillReason.bloom_saturated_global.code),
    ("evicted_symbol_bloom_hit", SpillReason.evicted_symbol_bloom_hit.code),
    ("unindexed_or_untargeted_eviction", SpillReason.unindexed_or_untargeted_eviction.code),
    ("catastrophic_overflow_fuse", SpillReason.catastrophic_overflow_fuse.code) ]

structure SpillDecision where
  status : SpillStatus
  reason : SpillReason
  should_escalate_to_ol : Bool
  deriving DecidableEq, Repr

/-- Hippocampal budget share: floor(10%) of total budget. -/
def hippBudgetBytes (budgetBytes : Nat) : Nat :=
  budgetBytes / 10

/-- Neocortical budget share: exact complement of hippocampal budget. -/
def neoBudgetBytes (budgetBytes : Nat) : Nat :=
  budgetBytes - hippBudgetBytes budgetBytes

/-- Maximum hippocampal token count fitting inside `hippBudgetBytes` minus `spillOverhead`,
clamped to `u32Max` so the emitted `u32` return never traps. -/
def maxHippoTokenCap (budgetBytes tokenWidth spillOverhead : Nat) : Nat :=
  let hipp := hippBudgetBytes budgetBytes
  if tokenWidth = 0 ∨ hipp ≤ spillOverhead then 0
  else Nat.min ((hipp - spillOverhead) / tokenWidth) u32Max

/-- Double-hashing stride forced odd so it is coprime to `bloomBits = 1024 = 2^10`. -/
def bloomStep (h2Raw : Nat) : Nat :=
  let raw := (h2Raw ||| 1) % bloomBits
  if raw = 0 then 1 else raw

/-- `probeIdx`-th bloom bit position in `[0, bloomBits)`. -/
def bloomProbeBit (h1 h2Raw probeIdx : Nat) : Nat :=
  (h1 + probeIdx * bloomStep h2Raw) % bloomBits

/-- Exact u64 wrapping-arithmetic mirror of the emitted Zig `bloomProbeBit`. -/
def bloomProbeBitU64 (h1 h2Raw probeIdx : Nat) : Nat :=
  ((h1 + (probeIdx * bloomStep h2Raw) % 2^64) % 2^64) % bloomBits

/-- Bloom filter saturation predicate (`popcount > 512`). -/
def bloomIsSaturated (popcount : Nat) : Bool :=
  decide (popcount > bloomSatMaxPopcount)

/-- Fail-closed SPILL decision table: any capacity/eviction/saturation/fuse flag
forces `.capacity_exceeded` and `should_escalate_to_ol = true`. -/
def spillDecide (saturated evictedHit catastrophic untargetedOrUnindexed noiseClean : Bool) : SpillDecision :=
  if catastrophic then
    { status := .capacity_exceeded, reason := .catastrophic_overflow_fuse, should_escalate_to_ol := true }
  else if saturated then
    { status := .capacity_exceeded, reason := .bloom_saturated_global, should_escalate_to_ol := true }
  else if evictedHit then
    { status := .capacity_exceeded, reason := .evicted_symbol_bloom_hit, should_escalate_to_ol := true }
  else if untargetedOrUnindexed then
    { status := .capacity_exceeded, reason := .unindexed_or_untargeted_eviction, should_escalate_to_ol := true }
  else if noiseClean then
    { status := .noise_shed, reason := .noise_dominated_clean, should_escalate_to_ol := false }
  else
    { status := .within_capacity, reason := .none, should_escalate_to_ol := false }

/-- Total token length across a list of half-open episodic spans `[s, e)`. -/
def spanTokenSum : List (Nat × Nat) → Nat
  | [] => 0
  | (s, e) :: rest => (e - s) + spanTokenSum rest

/-- Validates each span `[s, e)` is non-empty, ordered after `prevEnd`, and within `tailStart`. -/
def spanChainValid (prevEnd tailStart : Nat) : List (Nat × Nat) → Bool
  | [] => true
  | (s, e) :: rest =>
      decide (prevEnd ≤ s ∧ s < e ∧ e ≤ tailStart) && spanChainValid e tailStart rest

/-- Full episodic span-geometry validator matching `src/mega/cls/plan.zig`. -/
def spanGeometryValid (spans : List (Nat × Nat))
    (tailStart seqLen sepOverhead tailLen tokenCap : Nat) : Bool :=
  decide (spans.length ≤ maxEpisodicSpans ∧ tailStart ≤ seqLen) &&
  spanChainValid 0 tailStart spans &&
  decide (spanTokenSum spans + sepOverhead + tailLen ≤ tokenCap)

/-- Total packed LoRA byte count: `totalParamPerRank * rank + numTargets * 8`. -/
def loraPackedBytes (totalParamPerRank numTargets rank : Nat) : Nat :=
  totalParamPerRank * rank + numTargets * loraHeaderBytes

def loraTargetParamPerRank (target : Nat × Nat) : Nat :=
  target.1 + target.2

def loraTotalParamPerRank (targets : List (Nat × Nat)) : Nat :=
  (targets.map loraTargetParamPerRank).sum

def loraSliceWidth (target : Nat × Nat) (rank : Nat) : Nat :=
  (target.1 + target.2) * rank

/-- Prefix-sum byte offset for target `idx` placed directly after the target header table. -/
def loraSliceOffset (targets : List (Nat × Nat)) (rank idx : Nat) : Nat :=
  targets.length * loraHeaderBytes + ((targets.take idx).map (fun t => loraSliceWidth t rank)).sum

/-- Constants sanity certificate. -/
theorem cls_constants_valid :
    defaultBudgetBytes = 33554432 ∧
    bloomBytes * 8 = bloomBits ∧
    bloomSatMaxPopcount * 2 = bloomBits ∧
    bloomK < bloomBits ∧
    maxEpisodicSpans = 48 ∧
    defaultMaxHippoTokens = 1536 := by
  decide

/-- Theorem 1: Hippocampal (10%) and neocortical (90%+) budgets partition `B` exactly. -/
theorem budget_partition_exact (B : Nat) :
    hippBudgetBytes B + neoBudgetBytes B = B ∧
    hippBudgetBytes B * 10 ≤ B ∧
    neoBudgetBytes B * 10 ≥ 9 * B := by
  simp only [neoBudgetBytes, hippBudgetBytes]
  omega

/-- Theorem 2: The hippocampal token cap always fits within `hippBudgetBytes B`. -/
theorem hippo_token_cap_fits (B tokenWidth spillOverhead : Nat)
    (_hw : 0 < tokenWidth) (hov : spillOverhead ≤ hippBudgetBytes B) :
    maxHippoTokenCap B tokenWidth spillOverhead * tokenWidth + spillOverhead ≤ hippBudgetBytes B := by
  unfold maxHippoTokenCap
  dsimp only
  split
  · simp [hov]
  · have hmin : Nat.min ((hippBudgetBytes B - spillOverhead) / tokenWidth) u32Max ≤
        (hippBudgetBytes B - spillOverhead) / tokenWidth := Nat.min_le_left _ _
    have hmul : Nat.min ((hippBudgetBytes B - spillOverhead) / tokenWidth) u32Max * tokenWidth ≤
        ((hippBudgetBytes B - spillOverhead) / tokenWidth) * tokenWidth :=
      Nat.mul_le_mul_right tokenWidth hmin
    have hdiv : ((hippBudgetBytes B - spillOverhead) / tokenWidth) * tokenWidth ≤
        hippBudgetBytes B - spillOverhead :=
      Nat.div_mul_le_self (hippBudgetBytes B - spillOverhead) tokenWidth
    omega

/-- Companion bound: `maxHippoTokenCap` always fits in `u32`. -/
theorem hippo_token_cap_u32_bounds (B tokenWidth spillOverhead : Nat) :
    maxHippoTokenCap B tokenWidth spillOverhead ≤ u32Max := by
  unfold maxHippoTokenCap
  dsimp only
  split
  · exact Nat.zero_le _
  · exact Nat.min_le_right _ _

private theorem lor_one_mod_two (n : Nat) : (n ||| 1) % 2 = 1 := by
  have hbit : (n ||| 1).testBit 0 = true := by
    rw [Nat.testBit_or]
    simp
  rw [Nat.testBit_zero] at hbit
  exact decide_eq_true_eq.mp hbit

private theorem pow2_dvd_mul_odd : ∀ (k d s : Nat), s % 2 = 1 → 2^k ∣ d * s → 2^k ∣ d
  | 0, d, _, _, _ => ⟨d, by simp⟩
  | k + 1, d, s, hodd, hdvd => by
    rcases hdvd with ⟨q, hq⟩
    have hpow : 2^(k + 1) = 2 * 2^k := by rw [Nat.pow_succ, Nat.mul_comm]
    rw [hpow] at hq
    have hd_even : d % 2 = 0 := by
      have hds_even : (d * s) % 2 = 0 := by
        rw [hq, Nat.mul_assoc]
        exact Nat.mul_mod_right 2 _
      have hdecomp : d * s = (2 * (d / 2) + d % 2) * (2 * (s / 2) + 1) := by
        have hd1 : d = 2 * (d / 2) + d % 2 := (Nat.div_add_mod d 2).symm
        have hs1 : s = 2 * (s / 2) + 1 := by
          have := (Nat.div_add_mod s 2).symm
          omega
        rw [← hd1, ← hs1]
      have hmod_expand : (d * s) % 2 = d % 2 := by
        have h1 : (d * s) % 2 = ((d % 2) * (s % 2)) % 2 := Nat.mul_mod d s 2
        rw [h1, hodd, Nat.mul_one]
        exact Nat.mod_mod_of_dvd d ⟨1, by simp⟩
      omega
    have hd_half : d = 2 * (d / 2) := by
      have := Nat.div_add_mod d 2
      omega
    have hq' : (d / 2) * s = 2^k * q := by
      have hmul2 : 2 * ((d / 2) * s) = 2 * (2^k * q) := by
        calc 2 * ((d / 2) * s)
            = (2 * (d / 2)) * s := (Nat.mul_assoc 2 (d / 2) s).symm
          _ = d * s := by rw [← hd_half]
          _ = 2 * 2^k * q := hq
          _ = 2 * (2^k * q) := Nat.mul_assoc 2 (2^k) q
      exact Nat.eq_of_mul_eq_mul_left (by decide : 0 < 2) hmul2
    have hih : 2^k ∣ d / 2 := pow2_dvd_mul_odd k (d / 2) s hodd ⟨q, hq'⟩
    rcases hih with ⟨m, hm⟩
    exact ⟨m, by rw [hd_half, hm, hpow, Nat.mul_assoc]⟩

/-- Theorem 3a: Every bloom probe is strictly below `bloomBits = 1024`, and `bloomStep`
is always odd in `[1, 1024)`. -/
theorem bloom_probe_in_bounds (h1 h2 i : Nat) :
    bloomProbeBit h1 h2 i < bloomBits ∧
    1 ≤ bloomStep h2 ∧ bloomStep h2 < bloomBits ∧ bloomStep h2 % 2 = 1 := by
  have hbits_pos : 0 < bloomBits := by decide
  have hprobe_lt : bloomProbeBit h1 h2 i < bloomBits := Nat.mod_lt _ hbits_pos
  have hodd_raw : ((h2 ||| 1) % bloomBits) % 2 = 1 := by
    have hdvd : 2 ∣ bloomBits := ⟨512, by decide⟩
    rw [Nat.mod_mod_of_dvd (h2 ||| 1) hdvd]
    exact lor_one_mod_two h2
  have hraw_ne : (h2 ||| 1) % bloomBits ≠ 0 := by omega
  have hraw_lt : (h2 ||| 1) % bloomBits < bloomBits := Nat.mod_lt _ hbits_pos
  have hstep_eq : bloomStep h2 = (h2 ||| 1) % bloomBits := by
    simp [bloomStep, hraw_ne]
  rw [hstep_eq]
  exact ⟨hprobe_lt, by omega, hraw_lt, hodd_raw⟩

/-- General distinctness: because `bloomStep h2` is odd and `bloomBits = 2^10`,
all `bloomBits` consecutive probes are pairwise distinct. -/
theorem bloom_probes_distinct_full (h1 h2 i j : Nat)
    (hij : i < j) (hj : j < bloomBits) :
    bloomProbeBit h1 h2 i ≠ bloomProbeBit h1 h2 j := by
  intro heq
  unfold bloomProbeBit at heq
  have hstep_odd : bloomStep h2 % 2 = 1 := (bloom_probe_in_bounds h1 h2 0).2.2.2
  generalize bloomStep h2 = s at heq hstep_odd
  have hdiff : h1 + j * s = (h1 + i * s) + (j - i) * s := by
    have hji : j = i + (j - i) := by omega
    calc h1 + j * s
        = h1 + (i + (j - i)) * s := by rw [← hji]
      _ = h1 + (i * s + (j - i) * s) := by rw [Nat.add_mul]
      _ = (h1 + i * s) + (j - i) * s := by omega
  have hmod_zero : ((j - i) * s) % bloomBits = 0 := by
    have hpos : 0 < bloomBits := by decide
    have hlt1 : (h1 + i * s) % bloomBits < bloomBits := Nat.mod_lt _ hpos
    have hlt2 : ((j - i) * s) % bloomBits < bloomBits := Nat.mod_lt _ hpos
    rw [hdiff] at heq
    rw [Nat.add_mod (h1 + i * s) ((j - i) * s) bloomBits] at heq
    generalize (h1 + i * s) % bloomBits = a at heq hlt1
    generalize ((j - i) * s) % bloomBits = b at heq hlt2
    by_cases hsum : a + b < bloomBits
    · rw [Nat.mod_eq_of_lt hsum] at heq
      omega
    · have hsub_lt : a + b - bloomBits < bloomBits := by omega
      have hwrap : (a + b) % bloomBits = a + b - bloomBits := by
        rw [Nat.mod_eq_sub_mod (by omega)]
        exact Nat.mod_eq_of_lt hsub_lt
      rw [hwrap] at heq
      omega
  have hdvd_mul : 2^10 ∣ (j - i) * s := by
    have h1024 : (2^10 : Nat) = bloomBits := by decide
    rw [h1024]
    exact Nat.dvd_of_mod_eq_zero hmod_zero
  have hdvd_diff : 2^10 ∣ (j - i) := pow2_dvd_mul_odd 10 (j - i) s hstep_odd hdvd_mul
  rcases hdvd_diff with ⟨q, hq⟩
  have h1024 : (2^10 : Nat) = bloomBits := by decide
  rw [h1024] at hq
  cases q with
  | zero => omega
  | succ q' =>
    have : bloomBits * (q' + 1) ≥ bloomBits := by
      have : bloomBits * (q' + 1) = bloomBits * q' + bloomBits := Nat.mul_succ _ _
      omega
    omega

/-- Theorem 3b: All `k = 4` bloom probes (`0 ≤ i < j < 4`) are pairwise distinct. -/
theorem bloom_probes_distinct (h1 h2 i j : Nat)
    (hij : i < j) (hj : j < bloomK) :
    bloomProbeBit h1 h2 i ≠ bloomProbeBit h1 h2 j :=
  bloom_probes_distinct_full h1 h2 i j hij (Nat.lt_trans hj (by decide))

/-- Companion equivalence: u64 wrapping `+%`/`*%` followed by `% 1024` equals mathematical `Nat`. -/
theorem bloom_probe_u64_exact (h1 h2 i : Nat) :
    bloomProbeBitU64 h1 h2 i = bloomProbeBit h1 h2 i := by
  unfold bloomProbeBitU64 bloomProbeBit
  have hdvd : bloomBits ∣ 2^64 := ⟨2^54, by decide⟩
  rw [Nat.mod_mod_of_dvd _ hdvd]
  rw [Nat.add_mod, Nat.mod_mod_of_dvd _ hdvd, ← Nat.add_mod]

/-- Theorem 4: Bloom saturation is monotone in popcount (bitwise-OR merges preserve saturation). -/
theorem bloom_saturation_monotone (popcount popcount' : Nat)
    (hle : popcount ≤ popcount') (hsat : bloomIsSaturated popcount = true) :
    bloomIsSaturated popcount' = true := by
  unfold bloomIsSaturated bloomSatMaxPopcount at *
  simp only [decide_eq_true_eq] at *
  omega

/-- Theorem 5: SPILL decision is fail-closed: escalation and `.capacity_exceeded` hold
if and only if at least one safety trigger fires (zero silent false passes). -/
theorem spill_fail_closed_iff (sat hit cat unt ncl : Bool) :
    ((spillDecide sat hit cat unt ncl).should_escalate_to_ol = true ↔
      (sat || hit || cat || unt) = true) ∧
    ((spillDecide sat hit cat unt ncl).status = .capacity_exceeded ↔
      (sat || hit || cat || unt) = true) := by
  cases sat <;> cases hit <;> cases cat <;> cases unt <;> cases ncl <;> simp [spillDecide]

/-- Theorem 6: `noise_clean` yields `.noise_shed` if and only if no fail-closed trigger fires,
and never triggers escalation. -/
theorem spill_clean_disjoint (sat hit cat unt ncl : Bool) :
    ((spillDecide sat hit cat unt ncl).status = .noise_shed ↔
      (!(sat || hit || cat || unt) && ncl) = true) ∧
    ((spillDecide sat hit cat unt ncl).status = .noise_shed →
      (spillDecide sat hit cat unt ncl).reason = .noise_dominated_clean ∧
      (spillDecide sat hit cat unt ncl).should_escalate_to_ol = false) := by
  cases sat <;> cases hit <;> cases cat <;> cases unt <;> cases ncl <;> simp [spillDecide]

private theorem spanChainValid_lower_bound :
    ∀ (spans : List (Nat × Nat)) (prevEnd tailStart : Nat),
      spanChainValid prevEnd tailStart spans = true →
      ∀ (i : Nat) (hi : i < spans.length),
        prevEnd ≤ spans[i].1 ∧ spans[i].1 < spans[i].2 ∧ spans[i].2 ≤ tailStart
  | [], _, _, _, _, hi => absurd hi (Nat.not_lt_zero _)
  | (s, e) :: rest, prevEnd, tailStart, hvalid, i, hi => by
    simp only [spanChainValid, Bool.and_eq_true, decide_eq_true_eq] at hvalid
    rcases hvalid with ⟨⟨hprev, hlt, htail⟩, hrest⟩
    cases i with
    | zero =>
      exact ⟨hprev, hlt, htail⟩
    | succ i' =>
      have hi' : i' < rest.length := Nat.lt_of_succ_lt_succ hi
      have hrec := spanChainValid_lower_bound rest e tailStart hrest i' hi'
      exact ⟨Nat.le_trans (Nat.le_trans hprev (Nat.le_of_lt hlt)) hrec.1, hrec.2.1, hrec.2.2⟩

private theorem spanChainValid_ordered :
    ∀ (spans : List (Nat × Nat)) (prevEnd tailStart : Nat),
      spanChainValid prevEnd tailStart spans = true →
      ∀ (i j : Nat) (hij : i < j) (hj : j < spans.length),
        spans[i].2 ≤ spans[j].1
  | [], _, _, _, _, _, _, hj => absurd hj (Nat.not_lt_zero _)
  | (s, e) :: rest, prevEnd, tailStart, hvalid, i, j, hij, hj => by
    simp only [spanChainValid, Bool.and_eq_true, decide_eq_true_eq] at hvalid
    rcases hvalid with ⟨_, hrest⟩
    cases j with
    | zero => exact absurd hij (Nat.not_lt_zero _)
    | succ j' =>
      have hj' : j' < rest.length := Nat.lt_of_succ_lt_succ hj
      cases i with
      | zero =>
        exact (spanChainValid_lower_bound rest e tailStart hrest j' hj').1
      | succ i' =>
        exact spanChainValid_ordered rest e tailStart hrest i' j' (Nat.lt_of_succ_lt_succ hij) hj'

private theorem spanChainValid_sum_le :
    ∀ (spans : List (Nat × Nat)) (prevEnd tailStart : Nat),
      prevEnd ≤ tailStart →
      spanChainValid prevEnd tailStart spans = true →
      prevEnd + spanTokenSum spans ≤ tailStart
  | [], prevEnd, tailStart, hle, _ => by
    simp only [spanTokenSum, Nat.add_zero]
    exact hle
  | (s, e) :: rest, prevEnd, tailStart, _, hvalid => by
    simp only [spanChainValid, Bool.and_eq_true, decide_eq_true_eq] at hvalid
    rcases hvalid with ⟨⟨hprev, hlt, htail⟩, hrest⟩
    have hrec := spanChainValid_sum_le rest e tailStart htail hrest
    simp only [spanTokenSum]
    omega

/-- Theorem 7: Valid episodic span geometry guarantees non-empty, in-bounds, strictly ordered
and pairwise disjoint spans whose total tokens (including separators and tail) fit `tokenCap`. -/
theorem span_geometry_bounded (spans : List (Nat × Nat))
    (tailStart seqLen sepOverhead tailLen tokenCap : Nat)
    (hvalid : spanGeometryValid spans tailStart seqLen sepOverhead tailLen tokenCap = true) :
    spans.length ≤ maxEpisodicSpans ∧
    tailStart ≤ seqLen ∧
    (∀ (i : Nat) (hi : i < spans.length),
      spans[i].1 < spans[i].2 ∧ spans[i].2 ≤ tailStart ∧ tailStart ≤ seqLen) ∧
    (∀ (i j : Nat) (hij : i < j) (hj : j < spans.length),
      spans[i].2 ≤ spans[j].1) ∧
    spanTokenSum spans ≤ tailStart ∧
    spanTokenSum spans + sepOverhead + tailLen ≤ tokenCap := by
  unfold spanGeometryValid at hvalid
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hvalid
  rcases hvalid with ⟨⟨⟨hlen, hseq⟩, hchain⟩, hcap⟩
  refine ⟨hlen, hseq, ?_, ?_, ?_, hcap⟩
  · intro i hi
    have hb := spanChainValid_lower_bound spans 0 tailStart hchain i hi
    exact ⟨hb.2.1, hb.2.2, hseq⟩
  · intro i j hij hj
    exact spanChainValid_ordered spans 0 tailStart hchain i j hij hj
  · have hsum := spanChainValid_sum_le spans 0 tailStart (Nat.zero_le tailStart) hchain
    omega

private theorem lora_sum_scale :
    ∀ (targets : List (Nat × Nat)) (rank : Nat),
      (targets.map (fun t => loraSliceWidth t rank)).sum =
        loraTotalParamPerRank targets * rank
  | [], _ => by simp [loraTotalParamPerRank]
  | t :: rest, rank => by
    simp only [List.map_cons, List.sum_cons]
    rw [lora_sum_scale rest rank]
    simp only [loraTotalParamPerRank, List.map_cons, List.sum_cons, loraSliceWidth, loraTargetParamPerRank]
    rw [← Nat.add_mul]

private theorem list_take_map_sum_mono {α : Type} (f : α → Nat) :
    ∀ (xs : List α) (a b : Nat), a ≤ b →
      ((xs.take a).map f).sum ≤ ((xs.take b).map f).sum
  | [], _, _, _ => by simp
  | x :: rest, 0, b, _ => by simp
  | x :: rest, a + 1, 0, hab => absurd hab (by omega)
  | x :: rest, a + 1, b + 1, hab => by
    simp only [List.take_succ_cons, List.map_cons, List.sum_cons]
    have hrec := list_take_map_sum_mono f rest a b (Nat.le_of_succ_le_succ hab)
    omega

private theorem list_take_succ_map_sum {α : Type} (f : α → Nat) :
    ∀ (xs : List α) (i : Nat) (hi : i < xs.length),
      ((xs.take (i + 1)).map f).sum = ((xs.take i).map f).sum + f xs[i]
  | [], _, hi => absurd hi (Nat.not_lt_zero _)
  | x :: rest, 0, _ => by simp
  | x :: rest, i + 1, hi => by
    have hi' : i < rest.length := Nat.lt_of_succ_lt_succ hi
    simp only [List.take_succ_cons, List.map_cons, List.sum_cons, List.getElem_cons_succ]
    rw [list_take_succ_map_sum f rest i hi']
    omega

/-- Theorem 8: `loraPackedBytes` is monotone in rank, and prefix-sum offsets of
`(d_in + d_out) * r` slices are pairwise disjoint and fit inside `loraPackedBytes`. -/
theorem lora_pack_monotone_and_disjoint
    (p n r1 r2 : Nat) (targets : List (Nat × Nat)) (rank : Nat) :
    (r1 ≤ r2 → loraPackedBytes p n r1 ≤ loraPackedBytes p n r2) ∧
    (∀ (i : Nat) (hi : i < targets.length),
      targets.length * loraHeaderBytes ≤ loraSliceOffset targets rank i ∧
      loraSliceOffset targets rank i + loraSliceWidth targets[i] rank ≤
        loraPackedBytes (loraTotalParamPerRank targets) targets.length rank) ∧
    (∀ (i j : Nat) (hij : i < j) (hj : j < targets.length),
      loraSliceOffset targets rank i + loraSliceWidth targets[i] rank ≤
        loraSliceOffset targets rank j) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hr
    unfold loraPackedBytes
    have hmul : p * r1 ≤ p * r2 := Nat.mul_le_mul_left p hr
    omega
  · intro i hi
    refine ⟨by unfold loraSliceOffset; omega, ?_⟩
    unfold loraSliceOffset loraPackedBytes
    have hsucc := list_take_succ_map_sum (fun t => loraSliceWidth t rank) targets i hi
    have hmono := list_take_map_sum_mono (fun t => loraSliceWidth t rank) targets (i + 1) targets.length hi
    have htake_all : targets.take targets.length = targets := List.take_length
    rw [htake_all, lora_sum_scale targets rank] at hmono
    omega
  · intro i j hij _
    have hi : i < targets.length := Nat.lt_trans hij (by assumption)
    unfold loraSliceOffset
    have hsucc := list_take_succ_map_sum (fun t => loraSliceWidth t rank) targets i hi
    have hmono := list_take_map_sum_mono (fun t => loraSliceWidth t rank) targets (i + 1) j hij
    omega

end Cls
