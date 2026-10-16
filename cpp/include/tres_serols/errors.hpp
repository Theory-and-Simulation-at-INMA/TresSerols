/// @file
/// Exceptions thrown by the library. The C API turns them into status codes;
/// the Python module into the exceptions of tres_serols.exceptions.
#pragma once

#include <stdexcept>
#include <string>

namespace tres_serols
{

/// Base class of every error raised by the library.
class Error : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/// Inconsistent or invalid input: shapes, sizes, non-finite values, options.
class InvalidInput : public Error
{
public:
    using Error::Error;
};

/// The three acoustic bands are not isolated from the other bands near
/// \f$\Gamma\f$ (a crossing within the nodes the \f$\Gamma\f$ treatment
/// reads: refine the grid).
class GammaIsolationError : public InvalidInput
{
public:
    using InvalidInput::InvalidInput;
};

} // namespace tres_serols
