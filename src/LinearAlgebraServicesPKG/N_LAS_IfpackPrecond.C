//-------------------------------------------------------------------------
//   Copyright 2002-2026 National Technology & Engineering Solutions of
//   Sandia, LLC (NTESS).  Under the terms of Contract DE-NA0003525 with
//   NTESS, the U.S. Government retains certain rights in this software.
//
//   This file is part of the Xyce(TM) Parallel Electrical Simulator.
//
//   Xyce(TM) is free software: you can redistribute it and/or modify
//   it under the terms of the GNU General Public License as published by
//   the Free Software Foundation, either version 3 of the License, or
//   (at your option) any later version.
//
//   Xyce(TM) is distributed in the hope that it will be useful,
//   but WITHOUT ANY WARRANTY; without even the implied warranty of
//   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//   GNU General Public License for more details.
//
//   You should have received a copy of the GNU General Public License
//   along with Xyce(TM).
//   If not, see <http://www.gnu.org/licenses/>.
//-------------------------------------------------------------------------

//-------------------------------------------------------------------------
//
// Purpose        : Implementation file for the Ifpack2 preconditioner.
//
// Special Notes  : Migrated from Ifpack to Ifpack2 for Trilinos 17.x compatibility.
//
// Creator        : Heidi K. Thornquist, SNL, Electrical & Microsystem Modeling
//
// Creation Date  : 09/27/07
//
//
//
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>

// ---------- Standard Includes ----------
#include <sstream>

// ---------- Trilinos Includes ----------
#include <Ifpack2_Factory.hpp>
#include <Ifpack2_Preconditioner.hpp>
#include <Tpetra_CrsMatrix.hpp>
#include <Tpetra_MultiVector.hpp>

// ----------   Xyce Includes   ----------
#include <N_ERH_ErrorMgr.h>
#include <N_LAS_IfpackPrecond.h>
#include <N_LAS_MultiVector.h>
#include <N_LAS_Problem.h>
#include <N_LAS_TpetraProblem.h>
#include <N_LAS_TpetraMultiVector.h>
#include <N_LAS_TpetraHelpers.h>
#include <N_UTL_FeatureTest.h>
#include <N_UTL_OptionBlock.h>
#include <N_UTL_Timer.h>

namespace Xyce {
namespace Linear {

using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraCrsMatrix = Tpetra::CrsMatrix<Scalar,LO,GO,Node>;
using TpetraMultiVector = Tpetra::MultiVector<Scalar,LO,GO,Node>;

// static class member initializations
// Default preconditioner values
const bool   IfpackPrecond::useFactory_default_ = true;
const std::string IfpackPrecond::ifpackType_default_ = "ILUT";
const double IfpackPrecond::diagPerturb_default_= 0.0;
const int    IfpackPrecond::overlap_default_    = 0;
const double IfpackPrecond::dropTol_default_    = 1.0e-03;
const double IfpackPrecond::ilutFill_default_   = 2.0;
const double IfpackPrecond::rThresh_default_    = 1.0001;
const double IfpackPrecond::aThresh_default_    = 0.0001;

using Xyce::VERBOSE_LINEAR;

//-----------------------------------------------------------------------------
// Function      : IfpackPrecond::IfpackPrecond
// Purpose       : Constructor
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 09/27/07
//-----------------------------------------------------------------------------
IfpackPrecond::IfpackPrecond()
  : Preconditioner(),
    useFactory_(true),
    ifpackType_(ifpackType_default_),
    diagPerturb_(diagPerturb_default_),
    overlap_(overlap_default_),
    dropTol_(dropTol_default_),
    ilutFill_(ilutFill_default_),
    rThresh_(rThresh_default_),
    aThresh_(aThresh_default_)
{
}

//-----------------------------------------------------------------------------
// Function      : IfpackPrecond::setDefaultOptions
// Purpose       : resets Ifpack2 options
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 09/27/07
//-----------------------------------------------------------------------------
bool IfpackPrecond::setDefaultOptions()
{
  useFactory_ = useFactory_default_;
  ifpackType_ = ifpackType_default_;
  diagPerturb_ = diagPerturb_default_;
  dropTol_ = dropTol_default_;
  ilutFill_ = ilutFill_default_;
  rThresh_ = rThresh_default_;
  aThresh_ = aThresh_default_;
  overlap_ = overlap_default_;

  return true;
}

//-----------------------------------------------------------------------------
// Function      : IfpackPrecond::setOptions
// Purpose       : sets Ifpack2 options and params from modelblock
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquest, SNL, Electrical & Microsystem Modeling
// Creation Date : 09/27/07
//-----------------------------------------------------------------------------
bool IfpackPrecond::setOptions( const Util::OptionBlock & OB )
{
  Util::ParamList::const_iterator it_tpL = OB.begin();
  Util::ParamList::const_iterator end_tpL = OB.end();
  for (; it_tpL != end_tpL; ++it_tpL)
    {
      setParam( *it_tpL );
    }

  // store for restart of solver_
  if( &OB != options_.get() )
    {
      options_ = Teuchos::rcp( new Util::OptionBlock(OB) );
    }

  return true;
}

//-----------------------------------------------------------------------------
// Function      : IfpackPrecond::setParam
// Purpose       : sets Ifpack2 option
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 09/27/07
//-----------------------------------------------------------------------------
bool IfpackPrecond::setParam( const Util::Param & param )
{
  std::string tag = param.tag();
  std::string uTag = param.uTag();

  if( tag == "AZ_overlap" )
    overlap_ = param.getImmutableValue<int>();
  else if( tag == "AZ_athresh")
    aThresh_ = param.getImmutableValue<double>();
  else if( tag == "AZ_rthresh")
    rThresh_ = param.getImmutableValue<double>();
  else if( tag == "AZ_drop")
    dropTol_ = param.getImmutableValue<double>();
  else if( tag == "AZ_ilut_fill")
    ilutFill_ = param.getImmutableValue<double>();
  else if( tag == "use_ifpack_factory")
    useFactory_ = param.getImmutableValue<int>();
  else if( tag == "ifpack_type")
    ifpackType_ = param.usVal();
  else if( tag == "diag_perturb")
    diagPerturb_ = param.getImmutableValue<double>();
  else
    return false;

  return true;
}

//-----------------------------------------------------------------------------
// Function      : IfpackPrecond::initGraph
// Purpose       : Set up the preconditioner using the matrix structure.
// Special Notes : Migrated to Ifpack2 - uses Tpetra::CrsMatrix directly.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 09/27/07
//-----------------------------------------------------------------------------
bool IfpackPrecond::initGraph( const Teuchos::RCP<Problem> & problem )
{
  bool precStatus = true;

  Teuchos::RCP<TpetraProblem> eproblem = Teuchos::rcp_dynamic_cast<TpetraProblem>( problem );

  // Extract Tpetra::CrsMatrix directly from TpetraProblem.
  // Avoid dynamic_cast from Tpetra::Operator* to Tpetra::CrsMatrix*
  // because virtual inheritance makes it unreliable.
  Teuchos::RCP<TpetraCrsMatrix> tpetraMatrix =
    Teuchos::rcp_const_cast<TpetraCrsMatrix>(
      Teuchos::rcpFromRef(eproblem->tpetraCrsMatrixObj()));

  if (tpetraMatrix.is_null()) {
    Xyce::Report::DevelFatal0().in("IfpackPrecond::initGraph()")
      << "Could not extract Tpetra::CrsMatrix from problem!";
    return false;
  }

  // Create Ifpack2 factory and preconditioner.
  Ifpack2::Factory factory;

  // Convert fill factor to int for Ifpack2 params
  int ilutFillInt = static_cast<int>(ilutFill_);

  // Build the parameter list for Ifpack2
  Teuchos::ParameterList plist;
  plist.set("fact: ilut level-of-fill", ilutFill_);
  plist.set("fact: absolute threshold", aThresh_);
  plist.set("fact: relative threshold", rThresh_);
  plist.set("fact: drop tolerance", dropTol_);

  // For ILU-type preconditioners, use overlap
  if (overlap_ > 0) {
    plist.set("schwarz: overlap level", overlap_);
  }

  // Create the Ifpack2 preconditioner
  try {
    ifpack2Precond_ = factory.create(ifpackType_, Teuchos::rcp_const_cast<const TpetraCrsMatrix>(tpetraMatrix));
    ifpack2Precond_->setParameters(plist);
  }
  catch (std::exception& e) {
    Xyce::Report::DevelFatal0().in("IfpackPrecond::initGraph()")
      << "Failed to create Ifpack2 preconditioner: " << e.what();
    return false;
  }

  // Initialize computes the symbolic factorization
  ifpack2Precond_->initialize();

  return precStatus;
}

//-----------------------------------------------------------------------------
// Function      : IfpackPrecond::initValues
// Purpose       : Set the values for the preconditioner.
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 09/27/07
//-----------------------------------------------------------------------------
bool IfpackPrecond::initValues( const Teuchos::RCP<Problem> & problem )
{
  bool precStatus = true;
  problem_ = Teuchos::rcp_dynamic_cast<TpetraProblem>(problem);

  // The preconditioner was already created and initialized in initGraph.
  // Here we just need to make sure it's ready for compute().
  if (Teuchos::is_null(ifpack2Precond_)) {
    initGraph(problem);
  }

  // Compute() will be called next.

  return precStatus;
}

//-----------------------------------------------------------------------------
// Function      : IfpackPrecond::compute
// Purpose       : Compute a preconditioner M such that M ~= A^{-1}.
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 09/27/07
//-----------------------------------------------------------------------------
bool IfpackPrecond::compute()
{
  bool precStatus = true;

  if (Teuchos::is_null(ifpack2Precond_))
    return false;

  try {
    // Compute performs the numeric factorization
    ifpack2Precond_->compute();
  }
  catch (std::exception& e) {
    Xyce::Report::UserWarning0()
      << "IfpackPrecond::compute() failed: " << e.what();
    precStatus = false;
  }

  return precStatus;
}

//-----------------------------------------------------------------------------
// Function      : IfpackPrecond::apply
// Purpose       : Calls the actual preconditioner to apply y = M^{-1}*x.
// Special Notes : Migrated to use Tpetra::MultiVector.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL, Electrical & Microsystem Modeling
// Creation Date : 09/27/07
//-----------------------------------------------------------------------------
int IfpackPrecond::apply( MultiVector & x, MultiVector & y )
{
  int precStatus = 0;

  if (Teuchos::is_null(ifpack2Precond_))
    return -1;

  // Cast the abstract vectors to TpetraMultiVector to get Tpetra objects
  const TpetraVectorAccess* e_x = dynamic_cast<const TpetraVectorAccess*>( &x );
  TpetraVectorAccess* e_y = dynamic_cast<TpetraVectorAccess*>( &y );

  if (e_x && e_y) {
    ifpack2Precond_->apply(e_x->tpetraObj(), e_y->tpetraObj());
    precStatus = 0;
  }
  else {
    Xyce::Report::DevelFatal0().in("IfpackPrecond::apply()")
      << "Vectors are not TpetraMultiVector instances!";
    precStatus = -1;
  }

  return precStatus;
}

} // namespace Linear
} // namespace Xyce
