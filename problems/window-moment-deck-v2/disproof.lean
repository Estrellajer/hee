/-
solver: "@2018cx"
harness: "dot"
model: "undisclosed"
-/
import Mathlib

private def windowV2P : Equiv.Perm (Fin 32) where
  toFun := fun i => ([6, 16, 21, 11, 1, 10, 27, 28, 7, 18, 20, 31, 9, 0, 13, 22, 2, 3, 4, 5, 8, 12, 14, 15, 17, 19, 23, 24, 25, 26, 29, 30] : List (Fin 32))[i.val]!
  invFun := fun i => ([13, 4, 16, 17, 18, 19, 0, 8, 20, 12, 5, 3, 21, 14, 22, 23, 1, 24, 9, 25, 10, 2, 15, 26, 27, 28, 29, 6, 7, 30, 31, 11] : List (Fin 32))[i.val]!
  left_inv := by intro i; fin_cases i <;> decide
  right_inv := by intro i; fin_cases i <;> decide

private def windowV2Q : Equiv.Perm (Fin 32) where
  toFun := fun i => ([6, 16, 21, 1, 11, 10, 27, 28, 7, 18, 20, 9, 31, 0, 13, 22, 2, 3, 4, 5, 8, 12, 14, 15, 17, 19, 23, 24, 25, 26, 29, 30] : List (Fin 32))[i.val]!
  invFun := fun i => ([13, 3, 16, 17, 18, 19, 0, 8, 20, 11, 5, 4, 21, 14, 22, 23, 1, 24, 9, 25, 10, 2, 15, 26, 27, 28, 29, 6, 7, 30, 31, 12] : List (Fin 32))[i.val]!
  left_inv := by intro i; fin_cases i <;> decide
  right_inv := by intro i; fin_cases i <;> decide

set_option maxHeartbeats 4000000 in
theorem HEE.window_moment_deck_v2.disproof : ¬ HEE.window_moment_deck_v2 := by
  intro claim
  have sameDeck : (HEE.WindowMomentV2.deck windowV2P).Perm
      (HEE.WindowMomentV2.deck windowV2Q) := by decide
  obtain ⟨r, h | h⟩ := claim 26 windowV2P windowV2Q sameDeck
  · have hp : windowV2P r = windowV2P 0 := by
      have hz := (h 0).symm
      change windowV2P (r + 0) = windowV2P 0 at hz
      simpa only [Fin.add_zero] using hz
    have hr : r = 0 := windowV2P.injective hp
    subst r
    exact (by decide : windowV2Q 3 ≠ windowV2P (0 + 3)) (h 3)
  · have hp : windowV2P r = windowV2P 0 := by
      have hz := (h 0).symm
      change windowV2P (r - 0) = windowV2P 0 at hz
      have zeroSub : r - 0 = r := by
        apply Fin.ext
        change (32 + r.val) % 32 = r.val
        rw [Nat.add_comm, Nat.add_mod_right, Nat.mod_eq_of_lt r.isLt]
      simpa only [zeroSub] using hz
    have hr : r = 0 := windowV2P.injective hp
    subst r
    exact (by decide : windowV2Q 1 ≠ windowV2P (0 - 1)) (h 1)
