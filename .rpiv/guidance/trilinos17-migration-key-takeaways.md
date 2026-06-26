# Trilinos 17.x Migration — Key Takeaways

Portable lessons from migrating Xyce from the deprecated Epetra stack to Tpetra/Amesos2/Ifpack2. Reusable for any project migrating to Trilinos 17.x.

---

## 1. dynamic_cast Through Virtual Inheritance Is Unreliable

**Problem:** `Tpetra::CrsMatrix` virtually inherits from `Tpetra::Operator` via `Tpetra::RowMatrix`. `dynamic_cast<Tpetra::CrsMatrix*>(tpetraOperatorPtr)` crashes or returns null depending on the compiler.

**Safe pattern — store the concrete type separately:**

```cpp
// Header
class MyProblem {
  using TpetraOperator = Tpetra::Operator<SC,LO,GO,Node>;
  using TpetraCrsMatrix = Tpetra::CrsMatrix<SC,LO,GO,Node>;

  Teuchos::RCP<TpetraOperator> tpetraOp_;      // abstract interface
  Teuchos::RCP<TpetraCrsMatrix> tpetraMatrix_; // concrete type

public:
  const TpetraCrsMatrix& tpetraCrsMatrixObj() const { return *tpetraMatrix_; }
};

// Constructor — set both from the same source
const TpetraCrsMatrix& crsMat = tpetraA->tpetraObj();
tpetraMatrix_ = Teuchos::rcp(const_cast<TpetraCrsMatrix*>(&crsMat), false); // non-owning
tpetraOp_ = Teuchos::rcp(
    const_cast<TpetraOperator*>(static_cast<const TpetraOperator*>(&crsMat)), false);
```

**Why:** `static_cast` from derived→base is reliable; `dynamic_cast` base→derived through virtual inheritance is not. Amesos2, ShyLU, and Ifpack2 all need `TpetraCrsMatrix` specifically, not `Tpetra::Operator`.

---

## 2. fillComplete() Is Not Idempotent

**Problem:** Tpetra's `CrsMatrix::fillComplete()` throws `std::runtime_error` if called on an already-fill-complete matrix. Epetra's `FillComplete()` was idempotent.

**Pattern — guard with isFillComplete() + resumeFill():**

```cpp
void myFillComplete() {
  if (matrix_->isFillComplete())
    matrix_->resumeFill(); // re-enter fill-active state
  matrix_->fillComplete();
}
```

**Or skip if already complete:**

```cpp
void myFillComplete() {
  if (!matrix_->isFillComplete())
    matrix_->fillComplete();
}
```

**Why this matters:** In Newton iteration loops, the same matrix gets reassembled each iteration. The old Epetra code called `FillComplete()` unconditionally each pass. In Tpetra this throws on the second iteration.

**Also:** Single-process builds (no `Tpetra::Import` exporter) still need `fillComplete()` — don't skip it just because there's no overlap assembly.

---

## 3. int vs size_t — Silent Corruption

**Problem:** Tpetra's `CrsGraph` constructor expects `ArrayView<const size_t>` for `numIndicesPerRow`. Passing `int` data via `reinterpret_cast<const size_t*>` causes silent memory corruption (valgrind shows invalid reads / OOM).

**Fix — create a proper size_t copy:**

```cpp
// WRONG: reinterpret_cast int data as size_t
Teuchos::ArrayView<const size_t> view(
    reinterpret_cast<const size_t*>(numIndicesPerRow.data()),
    numIndicesPerRow.size()); // CORRUPTION: int read as size_t

// RIGHT: convert to size_t first
std::vector<size_t> numIndicesPerRowST(numIndicesPerRow.begin(),
                                       numIndicesPerRow.end());
Teuchos::ArrayView<const size_t> view(numIndicesPerRowST.data(),
                                      numIndicesPerRowST.size());
```

**Why:** On 64-bit systems, `int` is 4 bytes and `size_t` is 8 bytes. `reinterpret_cast` reads 8 bytes where only 4 are valid.

---

## 4. Teuchos Header Renames in Trilinos 17

Trilinos 17 renamed several Teuchos headers:

| Old (≤16) | New (17+) |
|-----------|-----------|
| `Teuchos_SerialComm.hpp` | `Teuchos_DefaultSerialComm.hpp` |
| `Teuchos_MpiComm.hpp` | `Teuchos_DefaultMpiComm.hpp` |
| `Teuchos_RCP.hpp` | Still valid (but includes changed) |

**Fix:** Update all includes. The old headers no longer exist in Trilinos 17.

---

## 5. GID Type Change (int → long long)

Tpetra's global ordinal (GO) type should be `long long` for large parallel problems. This propagates everywhere:

- Abstract interfaces (`ParMap`, `Graph`, `MultiVector`, `Matrix`)
- Transport layers (`GlobalAccessor`, `Migrate`)
- Topology (`getDepSolnGIDMap()` returns `std::map<long long, int>`)
- All consuming code

**Trait definition pattern:**

```cpp
using Scalar = double;
using LO = int;
using GO = long long;       // for large parallel circuits
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;
```

---

## 6. TransformTool / EpetraExt Replacement Strategy

EpetraExt graph transforms (BTF, AMD, Isorropia, singleton filter, reindex) are replaced by:

| Old (EpetraExt) | New Approach |
|-----------------|-------------|
| Global AMD ordering | `subList->set("Ordering", "AMD")` in Amesos2 ParameterList |
| Global BTF | `subList->set("Use_BTF", true)` in Amesos2 ParameterList |
| Isorropia partitioning | `Zoltan2::TpetraCrsMatrixAdapter` + `Zoltan2::PartitioningProblem` |
| Singleton filter | Eliminated — Tpetra handles natively |
| Reindex / SolverMap | `Tpetra::Import` with target `Tpetra::Map` |
| Scaling | `Tpetra::CrsMatrix::scale()` directly on matrix |

**Key architectural difference:** EpetraExt physically mutated the matrix graph *outside* the solver. In Trilinos 17, matrices are Kokkos views that cannot be mutated on the fly. Structural reordering is pushed *into* the solver via ParameterList; data permutation uses `Tpetra::Import`.

---

## 7. Build System Changes

**CMakeLists.txt / tps.cmake package swap:**

| Remove | Add / Promote |
|--------|---------------|
| `Epetra`, `EpetraExt` | `Tpetra` |
| `Amesos` | `Amesos2` (promote to required) |
| `Ifpack` | `Ifpack2` |
| `Triutils` | `Zoltan2` |
| `AztecOO` | `Belos` (already present) |
| — | `MueLu`, `Thyra`, `Stratimikos` |

**Minimum Trilinos version:** 13.5 → 17.0

**configure.ac:**
- Remove library checks: Triutils, Epetra, EpetraExt, Amesos, Ifpack, AztecOO
- Remove header checks: `Epetra_MultiVector.h`, `Ifpack_CrsRiluk.h`, `Amesos_Klu.h`
- Remove options: `--disable-isorropia`, `--disable-zoltan`, `--disable-amd`
- Make Amesos2 and Belos non-optional

**KLU → KLU2 rename:** All solver factory strings `"KLU"` → `"KLU2"`.

---

## 8. NOX Configuration for Tpetra

NOX must be configured with Tpetra adapters (not Epetra):

```
NOX_ENABLE_EPETRA=OFF
NOX_ENABLE_AztecOO=OFF
NOX_ENABLE_Ifpack=OFF
NOX_ENABLE_LOCA=ON   (must keep)
```

Verify NOX Tpetra adapters are compiled in the Trilinos 17 installation.

---

## 9. Kokkos Initialization

Trilinos 17 requires explicit Kokkos initialization in `main()`:

```cpp
int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  // ... simulation ...
  Kokkos::finalize();
  return 0;
}
```

---

## 10. Data Flow Comparison

### Before (Epetra):
```
Circuit Matrix → Epetra_CrsMatrix → Epetra_LinearProblem
    → TransformTool (BTF/AMD/Isorropia/SingletonFilter)
    → Amesos/AztecOO/Ifpack (Epetra-native solvers)
```

### After (Tpetra):
```
Circuit Matrix → Tpetra::CrsMatrix → Tpetra::Operator
    → (reordering via ParameterList: "Ordering"="AMD", "Use_BTF"=true)
    → (data permutation via Tpetra::Import + target Map)
    → (partitioning via Zoltan2 adapter)
    → Amesos2 Basker/KLU2 or Belos+Ifpack2 (Tpetra-native)
```

The TransformTool layer is eliminated entirely — the solver handles internally what used to be external graph transforms.

---

## Quick Reference: Epetra → Tpetra Type Mapping

| Epetra Type | Tpetra Replacement |
|-------------|-------------------|
| `Epetra_MultiVector` | `Tpetra::Vector<>` (1-col) or `Tpetra::MultiVector<>` |
| `Epetra_CrsMatrix` | `Tpetra::CrsMatrix<SC,LO,GO,Node>` |
| `Epetra_CrsGraph` | `Tpetra::CrsGraph<LO,GO,Node>` |
| `Epetra_LinearProblem` | `Tpetra::Operator<>` + `Tpetra::Map` |
| `Epetra_Import` | `Tpetra::Import<LO,GO,Node>` |
| `Epetra_Export` | `Tpetra::Export<LO,GO,Node>` |
| `Epetra_Map` | `Tpetra::Map<LO,GO,Node>` |
| `Epetra_MpiComm` | `Teuchos::MpiComm<int>` |
| `Epetra_SerialComm` | `Teuchos::SerialComm<int>` |
| `Epetra_Comm` | `Teuchos::Comm<int>` |
| `Epetra_Operator` | `Tpetra::Operator<SC,LO,GO,Node>` |
