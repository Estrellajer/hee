/-
solver: "@2018cx"
harness: "dot"
model: "undisclosed"
-/
import Mathlib

set_option maxHeartbeats 0
set_option maxRecDepth 100000

namespace RingRank

def ones (bs : List Bool) : Nat := bs.count true

def rank : List Bool → Nat
  | [] => 0
  | b::bs => rank bs + if b then Nat.choose bs.length (ones (b::bs)) else 0

def full (n : Nat) : Nat := (1 <<< n) - 1

theorem bitFull (n r : Nat) : (full n).testBit r = decide (r < n) := by
  simp [full, Nat.shiftLeft_eq]

theorem rank_lt (bs : List Bool) : rank bs < Nat.choose bs.length (ones bs) := by
  induction bs with
  | nil => decide
  | cons b bs ih =>
    cases b
    · cases h : ones bs with
      | zero =>
        have h' : ones (false::bs) = 0 := by simpa [ones] using h
        simpa [rank, h, h'] using ih
      | succ k =>
        have h' : ones (false::bs) = k+1 := by simpa [ones] using h
        simp [rank, h, h', Nat.choose_succ_succ] at *
        omega
    · have h : ones (true::bs) = ones bs + 1 := by simp [ones]
      simp [rank, h, Nat.choose_succ_succ] at *
      omega

def entry {n : Nat} (p : Vector (Vector Nat n) (n+1)) (k j : Nat) : Nat :=
  if hk : k < n+1 then
    if hj : j < n then p[k][j] else 0
  else 0

def widthEntry {n : Nat} (row : Vector Nat (n+1)) (k : Nat) : Nat :=
  if h : k < n+1 then row[k] else 0

def widths : (n : Nat) → Vector Nat (n+1)
  | 0 => Vector.ofFn fun _ => 1
  | n+1 =>
    let prior := widths n
    Vector.ofFn fun k =>
      if k.val = 0 then 1 else widthEntry prior (k.val-1) + widthEntry prior k.val

def fastWidth (n k : Nat) := widthEntry (widths n) k

theorem fastWidth_eq (n k : Nat) : fastWidth n k = Nat.choose n k := by
  induction n generalizing k with
  | zero => cases k <;> simp [fastWidth, widthEntry, widths]
  | succ n ih =>
    by_cases hk : k < n+2
    · cases k with
      | zero => simp [fastWidth, widthEntry, widths]
      | succ k =>
        have step : fastWidth (n+1) (k+1) = fastWidth n k + fastWidth n (k+1) := by
          simp [fastWidth, widthEntry, widths, hk]
        rw [step, ih, ih, Nat.choose_succ_succ]
    · rw [Nat.choose_eq_zero_of_lt (by omega : n+1 < k)]
      simp [fastWidth, widthEntry, hk]

def table : (n : Nat) → Vector (Vector Nat n) (n+1)
  | 0 => Vector.ofFn (fun _ => Vector.ofFn fun j : Fin 0 => j.elim0)
  | n+1 =>
    let prev := table n
    Vector.ofFn fun k => Vector.ofFn fun j =>
      let w := fastWidth n k.val
      let hi := if k.val = 0 then 0 else (entry prev (k.val-1) j.val) <<< w
      if j.val = n then
        if k.val = 0 then 0 else full (fastWidth n (k.val-1)) <<< w
      else
        entry prev k.val j.val ||| hi

def plane (n k j : Nat) := entry (table n) k j

theorem plane_step {n k j : Nat} (hk : k < n+2) (hj : j < n+1) :
    plane (n+1) k j =
      let w := Nat.choose n k
      if j = n then
        if k = 0 then 0 else full (Nat.choose n (k-1)) <<< w
      else
        plane n k j ||| (if k = 0 then 0 else plane n (k-1) j <<< w) := by
  simp [plane, table, entry, hk, hj, fastWidth_eq]


def marked : List Bool → Nat → Prop
  | [], _ => False
  | b::bs,j => if j = bs.length then b = true else marked bs j

theorem marked_lt {bs : List Bool} {j : Nat} (h : marked bs j) : j < bs.length := by
  induction bs with
  | nil => exact False.elim h
  | cons b bs ih =>
    simp only [marked] at h
    split at h <;> simp_all <;> omega

theorem marked_iff (bs : List Bool) (j : Nat) :
    marked bs j ↔ (bs.reverse)[j]? = some true := by
  induction bs with
  | nil => simp [marked]
  | cons b bs ih =>
    by_cases h : j = bs.length
    · subst j
      simp [marked, List.reverse_cons]
    · by_cases hj : j < bs.length
      · rw [List.reverse_cons, List.getElem?_append_left (by simpa using hj)]
        simpa [marked, h] using ih
      · have lh : bs.reverse.length ≤ j := by simpa using Nat.le_of_not_gt hj
        have nz : j - bs.length ≠ 0 := by omega
        have hh : ¬ marked bs j := fun hm => hj (marked_lt hm)
        rw [List.reverse_cons, List.getElem?_append_right lh]
        simp [marked, h, hh, List.getElem?_cons, nz]

theorem plane_has {bs : List Bool} {j : Nat} (h : marked bs j) :
    (plane bs.length (ones bs) j).testBit (rank bs) = true := by
  induction bs with
  | nil => exact False.elim h
  | cons b bs ih =>
    have hm : j < (b::bs).length := marked_lt h
    have hk : ones (b::bs) < bs.length + 2 := by
      unfold ones; exact Nat.lt_succ_of_le (by simpa using List.count_le_length (a := true) (l := b::bs))
    rw [List.length_cons, plane_step hk hm]
    have hr := rank_lt bs
    by_cases ht : j = bs.length
    · have hb : b = true := by simpa [marked, ht] using h
      subst b
      have hc : ones (true::bs) = ones bs + 1 := by simp [ones]
      simp [rank, ht, hc, Nat.testBit_shiftLeft, bitFull, hr, Nat.add_comm]
    · have hs : marked bs j := by simpa [marked, ht] using h
      have old := ih hs
      cases b
      · have hc : ones (false::bs) = ones bs := by simp [ones]
        simp [rank, ht, hc, old]
      · have hc : ones (true::bs) = ones bs + 1 := by simp [ones]
        simp [rank, ht, hc, Nat.testBit_shiftLeft, old, Nat.add_comm]

end RingRank

namespace RingTree

inductive T where
  | tip (bits : Nat)
  | fork (bits : Nat) (left right : T)

def total : T → Nat
  | .tip x | .fork x _ _ => x

def full (n : Nat) : Nat := (1 <<< n) - 1

def build (pieces : Nat → Nat) : Nat → Nat → T
  | 0, base => .tip (pieces base)
  | n+1, base =>
    let left := build pieces n base
    let right := build pieces n (base + 2^n)
    .fork (total left ||| total right) left right

def query (dead : Nat) (depth : Nat) (node : T) : Nat :=
  if dead = 0 then total node else
    match depth, node with
    | n+1, .fork _ left right =>
      query (dead &&& full (2^n)) n left ||| query (dead >>> (2^n)) n right
    | _, .tip bits => if dead.testBit 0 then 0 else bits
    | _, _ => 0

theorem total_has (pieces : Nat → Nat) (depth base i r : Nat)
    (hi : i < 2^depth) (hg : (pieces (base+i)).testBit r = true) :
    (total (build pieces depth base)).testBit r = true := by
  induction depth generalizing base i with
  | zero =>
    have hz : i = 0 := by simp at hi; omega
    simpa [hz, build, total] using hg
  | succ n ih =>
    change ((total (build pieces n base)) ||| (total (build pieces n (base+2^n)))).testBit r = true
    rw [Nat.testBit_or, Bool.or_eq_true]
    by_cases h : i < 2^n
    · exact Or.inl (ih base i h hg)
    · have h' : i - 2^n < 2^n := by rw [Nat.pow_succ] at hi; omega
      have hh : (pieces (base + 2^n + (i - 2^n))).testBit r = true := by
        rw [show base + 2^n + (i - 2^n) = base+i by omega]; exact hg
      exact Or.inr (ih (base + 2^n) (i - 2^n) h' hh)

theorem query_has (pieces : Nat → Nat) (depth base i r dead : Nat)
    (hi : i < 2^depth) (hd : dead.testBit i = false) (hg : (pieces (base+i)).testBit r = true) :
    (query dead depth (build pieces depth base)).testBit r = true := by
  induction depth generalizing base i dead with
  | zero =>
    have hz : i = 0 := by simp at hi; omega
    subst i
    simpa [query, build, total, hd] using hg
  | succ n ih =>
    by_cases ht : dead = 0
    · simp only [query, build, ht, ite_true]
      exact total_has pieces (n+1) base i r hi hg
    · simp only [query, ht, ite_false, build, Nat.testBit_or]
      by_cases h : i < 2^n
      · have hh : (dead &&& full (2^n)).testBit i = false := by simp [Nat.testBit_and, hd]
        simp [ih base i _ h hh hg]
      · have h' : i - 2^n < 2^n := by rw [Nat.pow_succ] at hi; omega
        have hh : (pieces (base + 2^n + (i - 2^n))).testBit r = true := by
          rw [show base + 2^n + (i - 2^n) = base+i by omega]; exact hg
        have hd' : (dead >>> 2^n).testBit (i-2^n) = false := by
          rw [Nat.testBit_shiftRight]
          rwa [show 2^n + (i-2^n) = i by omega]
        simp [ih (base + 2^n) _ _ h' hd' hh]

end RingTree
namespace RingBits

def encode : List Bool → Nat
  | [] => 0
  | b::bs => (if b then 1 else 0) ||| (encode bs <<< 1)

theorem encodeBit (bs : List Bool) (i : Nat) :
    (encode bs).testBit i = (bs[i]?).getD false := by
  induction bs generalizing i with
  | nil => simp [encode]
  | cons b bs ih =>
    cases i with
    | zero => cases b <;> simp [encode, Nat.testBit_shiftLeft, Nat.testBit_zero]
    | succ i =>
      have z : (if b then 1 else 0 : Nat).testBit (i+1) = false := by
        cases b
        · simp
        · apply Bool.eq_false_iff.mpr
          intro hh
          have hz := Nat.testBit_one_eq_true_iff_self_eq_zero.mp hh
          omega
      simp [encode, z, Nat.testBit_shiftLeft, ih]

theorem encodeBound (bs : List Bool) : encode bs < 2^bs.length := by
  induction bs with
  | nil => decide
  | cons b bs ih =>
    have ha : encode bs <<< 1 = 2 * encode bs := by simp [Nat.shiftLeft_eq, Nat.mul_comm]
    have hh : ((if b then 1 else 0) ||| (encode bs <<< 1)) ≤ (if b then 1 else 0) + (encode bs <<< 1) := Nat.or_le_add
    rw [ha] at hh
    have hbit : (if b then 1 else 0 : Nat) ≤ 1 := by cases b <;> decide
    change ((if b then 1 else 0) ||| (encode bs <<< 1)) < 2^(bs.length+1)
    rw [Nat.pow_succ, ha]
    omega

end RingBits

namespace RingBridge

def Robust (s : Finset (ZMod 31)) : Prop :=
  ∀ (f d : ZMod 31), d ≠ 0 → ∃ x ∈ s.erase f,
    x + d ∈ s.erase f ∧ x + 3*d ∈ s.erase f

theorem ofOriginal {s : Finset (ZMod 31)} (hcard : 2 ≤ s.card)
    (h : ∀ f ∈ s, ∀ d : ZMod 31, d ≠ 0 → ∃ x ∈ s.erase f,
      x + d ∈ s.erase f ∧ x + 3*d ∈ s.erase f) : Robust s := by
  intro f d hd
  by_cases hf : f ∈ s
  · exact h f hf d hd
  · obtain ⟨a, ha⟩ := Finset.card_pos.mp (show 0 < s.card by omega)
    obtain ⟨x, hx, h1, h3⟩ := h a ha d hd
    rw [Finset.erase_eq_of_notMem hf]
    exact ⟨x, Finset.mem_of_mem_erase hx, Finset.mem_of_mem_erase h1, Finset.mem_of_mem_erase h3⟩

theorem enlarge {s t : Finset (ZMod 31)} (ht : s ⊆ t) (hs : Robust s) : Robust t := by
  intro f d hd
  obtain ⟨x, hx, h1, h3⟩ := hs f d hd
  have hs' : s.erase f ⊆ t.erase f := by
    intro i hi
    obtain ⟨hn, hm⟩ := Finset.mem_erase.mp hi
    exact Finset.mem_erase.mpr ⟨hn, ht hm⟩
  exact ⟨x, hs' hx, hs' h1, hs' h3⟩

theorem exact14 {s : Finset (ZMod 31)} (hc : s.card ≤ 14) (hs : Robust s) :
    ∃ t : Finset (ZMod 31), t.card = 14 ∧ Robust t := by
  have hcap : 14 ≤ (Finset.univ : Finset (ZMod 31)).card := by decide
  obtain ⟨t, hst, _, htc⟩ := Finset.exists_subsuperset_card_eq
    (Finset.subset_univ s) hc hcap
  exact ⟨t, htc, enlarge hst hs⟩

theorem translateNormalize (s : Finset (ZMod 31)) (hcard : s.card = 14) (hs : Robust s) :
    ∃ t : Finset (ZMod 31), t.card = 14 ∧ 0 ∈ t ∧ 1 ∈ t ∧ 3 ∈ t ∧ Robust t := by
  obtain ⟨x, hx0, hx1, hx3⟩ := hs 0 1 (by decide)
  let e : ZMod 31 ≃ ZMod 31 := Equiv.addRight (-x)
  let t := s.map e.toEmbedding
  have tm (y : ZMod 31) : y ∈ t ↔ y + x ∈ s := by
    simp [t, e, Finset.mem_map_equiv]
  refine ⟨t, (Finset.card_map _).trans hcard, ?_, ?_, ?_, ?_⟩
  · rw [tm, zero_add]
    exact Finset.mem_of_mem_erase hx0
  · rw [tm, add_comm]
    exact Finset.mem_of_mem_erase hx1
  · rw [tm, add_comm]
    exact Finset.mem_of_mem_erase (by simpa using hx3)
  · intro f d hd
    obtain ⟨y, hy0, hy1, hy3⟩ := hs (f+x) d hd
    have m (z : ZMod 31) : z ∈ t.erase f ↔ z + x ∈ s.erase (f+x) := by
      simp [Finset.mem_erase, tm]
    refine ⟨y-x, ?_, ?_, ?_⟩
    · rw [m, sub_add_cancel]
      exact hy0
    · rw [m]
      convert hy1 using 1; abel
    · rw [m]
      convert hy3 using 1; abel

def anchor : Finset (ZMod 31) := {0,1,3}

def freeIndex (i : Fin 28) : ZMod 31 :=
  ((if i.val = 0 then 2 else i.val+3 : Nat) : ZMod 31)

def free (s : Finset (ZMod 31)) : List Bool :=
  List.ofFn fun i => decide (freeIndex i ∈ s)

theorem freeLen (s : Finset (ZMod 31)) : (free s).length = 28 := by simp [free]

theorem freeInjective : Function.Injective freeIndex := by
  have h : ∀ i j : Fin 28, freeIndex i = freeIndex j → i = j := by decide +kernel
  intro i j hij
  exact h i j hij

theorem freeImage (x : ZMod 31) : (∃ i : Fin 28, freeIndex i = x) ↔ x ∉ anchor := by
  have h : ∀ x : ZMod 31, (∃ i : Fin 28, freeIndex i = x) ↔ x ∉ anchor := by decide +kernel
  exact h x

theorem freeCount (s : Finset (ZMod 31)) (hc : s.card = 14) (h0 : 0 ∈ s) (h1 : 1 ∈ s) (h3 : 3 ∈ s) :
    (free s).count true = 11 := by
  let e : Fin 28 ↪ ZMod 31 := ⟨freeIndex, freeInjective⟩
  let f : Finset (Fin 28) := Finset.univ.filter (fun i => freeIndex i ∈ s)
  have e' (i : Fin 28) : e i = freeIndex i := rfl
  have hm : f.map e = s \ anchor := by
    ext x
    simp only [f, Finset.mem_sdiff, Finset.mem_map, Finset.mem_filter, Finset.mem_univ,
      true_and, e']
    constructor
    · intro ⟨i, hi, he⟩
      exact ⟨by simpa [he] using hi, (freeImage x).mp ⟨i,he⟩⟩
    · intro ⟨hs, ha⟩
      obtain ⟨i, hi⟩ := (freeImage x).mpr ha
      exact ⟨i, by simpa [hi] using hs, hi⟩
  have ah : anchor ⊆ s := by
    intro x hx
    simp [anchor] at hx
    rcases hx with rfl | rfl | rfl
    · exact h0
    · exact h1
    · exact h3
  have ac : anchor.card = 3 := by decide
  have ff : (free s).count true = f.card := by
    simp only [free, List.count_ofFn, f, decide_eq_true_eq]
  rw [ff, ← Finset.card_map e, hm, Finset.card_sdiff_of_subset ah, hc, ac]

def mark (s : Finset (ZMod 31)) (i : Nat) : Bool := decide ((i : ZMod 31) ∈ s)

theorem markFree (s : Finset (ZMod 31)) (i : Nat) (hi : i < 31) (h0 : i ≠ 0)
    (h1 : i ≠ 1) (h3 : i ≠ 3) :
    (free s)[i-(if i = 2 then 2 else 3)]? = some (mark s i) := by
  have hj : i-(if i = 2 then 2 else 3) < 28 := by
    by_cases h2 : i = 2 <;> simp only [h2, ite_true, ite_false] <;> omega
  rw [free, List.getElem?_ofFn, dite_eq_left hj]
  by_cases h2 : i = 2
  · subst i; rfl
  · have hj0 : i-3 ≠ 0 := by omega
    have hidx : i-3+3 = i := by omega
    simp [freeIndex, h2, hj0, hidx, mark]

theorem tapNat {s : Finset (ZMod 31)} (hs : Robust s) (f d : Nat)
    (_hf : f < 31) (hd : d < 31) (hd0 : d ≠ 0) :
    ∃ x : Nat, x < 31 ∧ x ≠ f ∧ (x+d)%31 ≠ f ∧ (x+3*d)%31 ≠ f ∧
      mark s x = true ∧ mark s ((x+d)%31) = true ∧ mark s ((x+3*d)%31) = true := by
  have hdn : (d : ZMod 31) ≠ 0 := by
    intro he
    have hh := ZMod.val_natCast_of_lt hd
    rw [he, ZMod.val_zero] at hh
    exact hd0 hh.symm
  obtain ⟨x, hx, h1, h3⟩ := hs (f : ZMod 31) (d : ZMod 31) hdn
  rw [Finset.mem_erase] at hx h1 h3
  have cast0 : (x.val : ZMod 31) = x := ZMod.natCast_zmod_val _
  have cast1 : (((x.val+d)%31 : Nat) : ZMod 31) = x+(d : ZMod 31) := by
    rw [ZMod.natCast_mod, Nat.cast_add, cast0]
  have cast3 : (((x.val+3*d)%31 : Nat) : ZMod 31) = x+3*(d : ZMod 31) := by
    rw [ZMod.natCast_mod, Nat.cast_add, Nat.cast_mul, cast0, Nat.cast_ofNat]
  refine ⟨x.val, ZMod.val_lt _, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro he
    apply hx.1
    rw [← cast0, he]
  · intro he
    apply h1.1
    rw [← cast1, he]
  · intro he
    apply h3.1
    rw [← cast3, he]
  · simpa only [mark, cast0, decide_eq_true_eq] using hx.2
  · simpa only [mark, cast1, decide_eq_true_eq] using h1.2
  · simpa only [mark, cast3, decide_eq_true_eq] using h3.2

end RingBridge
-- Append after TreeProof.lean.
namespace RingVerify

def strideOrder : List Nat :=
  [1,18,7,22,12,15,25,20,8,3,21,27,2,5,17,26,28,6,10,30,24,19,9,11,4,13,23,14,29,16]

def tap (x d : Nat) := (x+d)%31
def third (x d : Nat) := (x+3*d)%31

def deleted (d f : Nat) : Nat :=
  (1 <<< f) ||| (1 <<< ((f+31-d)%31)) ||| (1 <<< ((f+93-3*d)%31))

theorem deleted_safe (i d f : Nat)
    (hi : i < 31) (hd : d < 31) (hf : f < 31)
    (h0 : i ≠ f) (h1 : tap i d ≠ f) (h3 : third i d ≠ f) :
    (deleted d f).testBit i = false := by
  have h1' : (f + 31 - d) % 31 ≠ i := by
    intro e
    apply h1
    unfold tap
    omega
  have h3' : (f + 93 - 3*d) % 31 ≠ i := by
    intro e
    apply h3
    unfold third
    omega
  have e (x : Nat) (hx : x ≠ i) : (1 <<< x).testBit i = false := by
    rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.testBit_two_pow, decide_eq_false_iff_not]
    exact hx
  simp only [deleted, Nat.testBit_or, e f (Ne.symm h0), e _ h1', e _ h3', Bool.false_or]

def oneStep (x : Nat → Nat) (live d : Nat) : Nat :=
  if live = 0 then 0 else
  let pieces := fun i => if i < 31 then live &&& x i &&& x (tap i d) &&& x (third i d) else 0
  let tree := RingTree.build pieces 5 0
  (List.range 31).foldl (fun acc f =>
    if acc = 0 then 0 else acc &&& RingTree.query (deleted d f) 5 tree) live

def HasTaps (x : Nat → Nat) (r : Nat) : Prop :=
  ∀ f d : Nat, f < 31 → 0 < d → d < 31 → ∃ i : Nat,
    i < 31 ∧ i ≠ f ∧ tap i d ≠ f ∧ third i d ≠ f ∧
    (x i).testBit r = true ∧ (x (tap i d)).testBit r = true ∧ (x (third i d)).testBit r = true

theorem fold_has {a : Nat} {fs : List Nat} {g : Nat → Nat}
    {r : Nat} (h : a.testBit r = true)
    (hh : ∀ f ∈ fs, (g f).testBit r = true) :
    (fs.foldl (fun acc f => if acc = 0 then 0 else acc &&& g f) a).testBit r = true := by
  induction fs generalizing a with
  | nil => simpa using h
  | cons f fs ih =>
    have nz : a ≠ 0 := by intro e; simp [e] at h
    simp only [List.foldl_cons, nz, ite_false]
    apply ih
    · simp [Nat.testBit_and, h, hh f (by simp)]
    · intro v hv; exact hh v (by simp [hv])

theorem oneStep_has {x : Nat → Nat} {live d r : Nat} (hl : live.testBit r = true)
    (h : HasTaps x r) (h0 : 0 < d) (hd : d < 31) :
    (oneStep x live d).testBit r = true := by
  have nz : live ≠ 0 := by intro e; simp [e] at hl
  unfold oneStep
  simp only [nz, ite_false]
  apply fold_has hl
  intro f hf
  have hf' := List.mem_range.mp hf
  obtain ⟨i, hi, hm0, hm1, hm3, ht0, ht1, ht3⟩ := h f d hf' h0 hd
  have hi' : i < 2^5 := by omega
  refine RingTree.query_has _ 5 0 i r _ hi' (deleted_safe i d f hi hd hf' hm0 hm1 hm3) ?_
  simp [hi, Nat.testBit_and, hl, ht0, ht1, ht3]

theorem order_range : ∀ d ∈ strideOrder, 0 < d ∧ d < 31 := by
  simp only [strideOrder, List.mem_cons, List.not_mem_nil, or_false]
  intro d h
  omega

theorem allSteps_has {x : Nat → Nat} {live r : Nat} (hl : live.testBit r = true) (h : HasTaps x r) :
    (strideOrder.foldl (oneStep x) live).testBit r = true := by
  have aux (ds : List Nat) (a : Nat) (ha : a.testBit r = true)
      (hh : ∀ d ∈ ds, 0 < d ∧ d < 31) :
      (ds.foldl (oneStep x) a).testBit r = true := by
    induction ds generalizing a with
    | nil => simpa using ha
    | cons d ds ih =>
      simp only [List.foldl_cons]
      have dd := hh d (by simp)
      apply ih _ (oneStep_has ha h dd.1 dd.2)
      intro e he
      exact hh e (by simp [he])
  exact aux _ _ hl order_range

end RingVerify
namespace RingBatch

def fixedBits (f : Nat) : List Bool := List.ofFn fun i : Fin 6 => f.testBit i
def need (f : Nat) : Nat := 11 - RingRank.ones (fixedBits f)

def word (t : Vector (Vector Nat 22) 23) (f k width i : Nat) : Nat :=
  if i = 0 ∨ i = 1 ∨ i = 3 then RingRank.full width
  else
    let j := i - (if i = 2 then 2 else 3)
    if j < 22 then RingRank.entry t k j
    else if f.testBit (j-22) then RingRank.full width else 0

def batch (f : Nat) : Nat :=
  let k := need f
  let width := RingRank.fastWidth 22 k
  let x := word (RingRank.table 22) f k width
  RingVerify.strideOrder.foldl (RingVerify.oneStep x) (RingRank.full width)

end RingBatch
-- Concatenate after BitList.lean, RankPlanes.lean, and Batch.lean.
namespace RingBatch

theorem fixedBits_encode (high : List Bool) (h : high.length = 6) :
    fixedBits (RingBits.encode high) = high := by
  refine List.ext_getElem ?_ ?_
  · simp only [fixedBits, List.length_ofFn, h]
  · intro i hi hh
    simp only [fixedBits, List.getElem_ofFn, RingBits.encodeBit,
      List.getElem?_eq_getElem hh, Option.getD_some]

theorem highBit (bs : List Bool) (j : Nat) (hj : 22 ≤ j) :
    (RingBits.encode (bs.drop 22)).testBit (j-22) = (bs[j]?).getD false := by
  rw [RingBits.encodeBit, List.getElem?_drop, show 22+(j-22)=j by omega]

theorem fixedBound (bs : List Bool) (hb : bs.length = 28) :
    RingBits.encode (bs.drop 22) < 64 := by
  have h : (bs.drop 22).length = 6 := by simp [hb]
  have hpow : (2 : Nat)^6 = 64 := by decide
  have he := RingBits.encodeBound (bs.drop 22)
  rw [h, hpow] at he
  exact he

theorem needLow (bs : List Bool) (hb : bs.length = 28) (hc : bs.count true = 11) :
    need (RingBits.encode (bs.drop 22)) = RingRank.ones (bs.take 22).reverse := by
  have h : (bs.drop 22).length = 6 := by simp [hb]
  have hcount : (bs.take 22).count true + (bs.drop 22).count true = 11 := by
    rw [← List.count_append, List.take_append_drop, hc]
  simp only [need, fixedBits_encode _ h, RingRank.ones, List.count_reverse]
  omega

theorem lowMarked (bs : List Bool) (j : Nat) (hj : j < 22) (h : bs[j]? = some true) :
    RingRank.marked (bs.take 22).reverse j := by
  rw [RingRank.marked_iff, List.reverse_reverse, List.getElem?_take_of_lt hj]
  exact h

end RingBatch
namespace RingFinish

open RingRank RingBits RingBridge RingBatch RingVerify

theorem noNormalized
    (hcert : ∀ f : Fin 64, batch f.val = 0)
    (hfix : ∀ hi : List Bool, hi.length = 6 → fixedBits (encode hi) = hi)
    {s : Finset (ZMod 31)} (hc : s.card = 14)
    (h0 : 0 ∈ s) (h1 : 1 ∈ s) (h3 : 3 ∈ s) (hrob : Robust s) : False := by
  let lo := (free s).take 22
  let hi := (free s).drop 22
  let bs := lo.reverse
  let f := encode hi
  have hlen : bs.length = 22 := by simp [bs, lo, freeLen]
  have hlenHi : hi.length = 6 := by simp [hi, freeLen]
  have hf : f < 64 := by
    have he := encodeBound hi
    rw [hlenHi] at he
    exact he
  have hcount : ones bs + ones hi = 11 := by
    simp only [ones, bs, List.count_reverse]
    rw [← List.count_append, show lo ++ hi = free s from List.take_append_drop _ _]
    exact freeCount s hc h0 h1 h3
  have hk : need f = ones bs := by
    unfold need
    rw [hfix hi hlenHi]
    omega
  let r := rank bs
  have hr : r < fastWidth 22 (need f) := by
    have h := rank_lt bs
    simpa only [r, fastWidth_eq, hlen, hk] using h
  let x := word (table 22) f (need f) (fastWidth 22 (need f))
  have anchorBit : (RingRank.full (fastWidth 22 (need f))).testBit r = true := by
    simp only [bitFull, decide_eq_true_eq]
    exact hr
  have cover (i : Nat) (hilen : i < 31) (hm : mark s i = true) :
      (x i).testBit r = true := by
    by_cases hanchor : i = 0 ∨ i = 1 ∨ i = 3
    · simpa only [x, word, ite_eq_left hanchor] using anchorBit
    · have hi0 : i ≠ 0 := fun h => hanchor (.inl h)
      have hi1 : i ≠ 1 := fun h => hanchor (.inr (.inl h))
      have hi3 : i ≠ 3 := fun h => hanchor (.inr (.inr h))
      let j := i-(if i=2 then 2 else 3)
      have matchMark : (free s)[j]? = some true := by
        rw [show j=i-(if i=2 then 2 else 3) from rfl, markFree s i hilen hi0 hi1 hi3, hm]
      have eos : (x i) = if j < 22 then plane 22 (need f) j
          else if f.testBit (j-22) then RingRank.full (fastWidth 22 (need f)) else 0 := by
        simp only [x, word, ite_eq_right hanchor, j, plane]
      rw [eos]
      by_cases hj : j < 22
      · have lb : lo[j]? = some true := by
          simp only [lo, List.getElem?_take_of_lt hj, matchMark]
        have mb : marked bs j := (marked_iff bs j).2 (by simpa [bs] using lb)
        have hb := plane_has mb
        simpa only [hj, ite_true, hlen, hk, r] using hb
      · have hb : f.testBit (j-22) = true := by
          have ht : hi[j-22]? = some true := by
            change ((free s).drop 22)[j-22]? = some true
            rw [List.getElem?_drop, show 22 + (j-22) = j by omega, matchMark]
          simp only [f, encodeBit, ht, Option.getD_some]
        simpa only [hj, ite_false, hb, ite_true] using anchorBit
  have htaps : HasTaps x r := by
    intro failure d hfailure hd hd'
    obtain ⟨i, il, im0, im1, im3, he0, he1, he3⟩ :=
      tapNat hrob failure d hfailure hd' (by omega)
    refine ⟨i, il, im0, im1, im3, cover _ il he0, cover _ (by unfold tap; omega) he1,
      cover _ (by unfold third; omega) he3⟩
  have survive := allSteps_has (x := x) (live := RingRank.full (fastWidth 22 (need f))) (r := r) anchorBit htaps
  change (batch f).testBit r = true at survive
  have hz : batch f = 0 := hcert ⟨f,hf⟩
  rw [hz] at survive
  simp at survive

end RingFinish
namespace RingBatch

theorem passed (f : Fin 64) : batch f.val = 0 := by
  fin_cases f
  · change batch 0 = 0
    decide +kernel
  · change batch 1 = 0
    decide +kernel
  · change batch 2 = 0
    decide +kernel
  · change batch 3 = 0
    decide +kernel
  · change batch 4 = 0
    decide +kernel
  · change batch 5 = 0
    decide +kernel
  · change batch 6 = 0
    decide +kernel
  · change batch 7 = 0
    decide +kernel
  · change batch 8 = 0
    decide +kernel
  · change batch 9 = 0
    decide +kernel
  · change batch 10 = 0
    decide +kernel
  · change batch 11 = 0
    decide +kernel
  · change batch 12 = 0
    decide +kernel
  · change batch 13 = 0
    decide +kernel
  · change batch 14 = 0
    decide +kernel
  · change batch 15 = 0
    decide +kernel
  · change batch 16 = 0
    decide +kernel
  · change batch 17 = 0
    decide +kernel
  · change batch 18 = 0
    decide +kernel
  · change batch 19 = 0
    decide +kernel
  · change batch 20 = 0
    decide +kernel
  · change batch 21 = 0
    decide +kernel
  · change batch 22 = 0
    decide +kernel
  · change batch 23 = 0
    decide +kernel
  · change batch 24 = 0
    decide +kernel
  · change batch 25 = 0
    decide +kernel
  · change batch 26 = 0
    decide +kernel
  · change batch 27 = 0
    decide +kernel
  · change batch 28 = 0
    decide +kernel
  · change batch 29 = 0
    decide +kernel
  · change batch 30 = 0
    decide +kernel
  · change batch 31 = 0
    decide +kernel
  · change batch 32 = 0
    decide +kernel
  · change batch 33 = 0
    decide +kernel
  · change batch 34 = 0
    decide +kernel
  · change batch 35 = 0
    decide +kernel
  · change batch 36 = 0
    decide +kernel
  · change batch 37 = 0
    decide +kernel
  · change batch 38 = 0
    decide +kernel
  · change batch 39 = 0
    decide +kernel
  · change batch 40 = 0
    decide +kernel
  · change batch 41 = 0
    decide +kernel
  · change batch 42 = 0
    decide +kernel
  · change batch 43 = 0
    decide +kernel
  · change batch 44 = 0
    decide +kernel
  · change batch 45 = 0
    decide +kernel
  · change batch 46 = 0
    decide +kernel
  · change batch 47 = 0
    decide +kernel
  · change batch 48 = 0
    decide +kernel
  · change batch 49 = 0
    decide +kernel
  · change batch 50 = 0
    decide +kernel
  · change batch 51 = 0
    decide +kernel
  · change batch 52 = 0
    decide +kernel
  · change batch 53 = 0
    decide +kernel
  · change batch 54 = 0
    decide +kernel
  · change batch 55 = 0
    decide +kernel
  · change batch 56 = 0
    decide +kernel
  · change batch 57 = 0
    decide +kernel
  · change batch 58 = 0
    decide +kernel
  · change batch 59 = 0
    decide +kernel
  · change batch 60 = 0
    decide +kernel
  · change batch 61 = 0
    decide +kernel
  · change batch 62 = 0
    decide +kernel
  · change batch 63 = 0
    decide +kernel

end RingBatch
-- Extend any putative solution to exactly 14 marks and translate a surviving
-- stride-one tap to {0,1,3}. The 64 checked cases cover the six high bits of
-- the remaining 28 slots; each packed word comprises only exact-weight masks.
theorem HEE.cyclic_three_tap_mask.disproof : ¬ HEE.cyclic_three_tap_mask := by
  intro h
  obtain ⟨s, hmin, hmax, h⟩ := h
  obtain ⟨t, ht, hrob⟩ := RingBridge.exact14 hmax (RingBridge.ofOriginal hmin h)
  obtain ⟨u, hu, h0, h1, h3, hr⟩ := RingBridge.translateNormalize t ht hrob
  exact RingFinish.noNormalized RingBatch.passed RingBatch.fixedBits_encode hu h0 h1 h3 hr
