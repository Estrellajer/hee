/-
solver: "@2018cx"
harness: "dot"
model: "undisclosed"
-/
import Mathlib

private def windowP : Equiv.Perm (Fin 11) where
  toFun := fun i => ([0, 4, 7, 9, 2, 8, 1, 3, 6, 10, 5] : List (Fin 11))[i.val]!
  invFun := fun i => ([0, 6, 4, 7, 1, 10, 8, 2, 5, 3, 9] : List (Fin 11))[i.val]!
  left_inv := by intro i; fin_cases i <;> decide
  right_inv := by intro i; fin_cases i <;> decide

private def windowQ : Equiv.Perm (Fin 11) where
  toFun := fun i => ([0, 5, 10, 3, 6, 1, 2, 8, 9, 4, 7] : List (Fin 11))[i.val]!
  invFun := fun i => ([0, 5, 6, 3, 9, 1, 4, 10, 7, 8, 2] : List (Fin 11))[i.val]!
  left_inv := by intro i; fin_cases i <;> decide
  right_inv := by intro i; fin_cases i <;> decide

theorem HEE.window_moment_deck.disproof : ¬ HEE.window_moment_deck := by
  intro claim
  have sameDeck : (HEE.WindowMoment.deck windowP).Perm (HEE.WindowMoment.deck windowQ) := by
    decide
  obtain ⟨r, h | h⟩ := claim 6 windowP windowQ sameDeck
  · have hp : windowP r = windowP 0 := by
      have hz := (h 0).symm
      change windowP (r + 0) = windowP 0 at hz
      simpa only [Fin.add_zero] using hz
    have hr : r = 0 := windowP.injective hp
    subst r
    exact (by decide : windowQ 1 ≠ windowP (0 + 1)) (h 1)
  · have hp : windowP r = windowP 0 := by
      have hz := (h 0).symm
      change windowP (r - 0) = windowP 0 at hz
      have zeroSub : r - 0 = r := by
        apply Fin.ext
        change (11 + r.val) % 11 = r.val
        rw [Nat.add_comm, Nat.add_mod_right, Nat.mod_eq_of_lt r.isLt]
      simpa only [zeroSub] using hz
    have hr : r = 0 := windowP.injective hp
    subst r
    exact (by decide : windowQ 3 ≠ windowP (0 - 3)) (h 3)
