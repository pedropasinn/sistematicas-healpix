// Operação sem estado para XLA em CPU. D é o fator de precisão em CSR.
// O código só acelera D^T D x. Toda a dinâmica do HMC fica em JAX.
#include <algorithm>
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;
using Real = ffi::Buffer<ffi::DataType::F64>;
using Inteiro = ffi::Buffer<ffi::DataType::S32>;

template<int B>
void aplicar(const double* d, const int* idx, const int* ptr, const double* x,
             double* out, int n) {
  std::fill(out, out+n*B, 0.);
  for (int i=0; i<n; ++i) {
    double aux[B]={};
    for (int j=ptr[i]; j<ptr[i+1]; ++j)
      for (int k=0; k<B; ++k) aux[k] += d[j]*x[B*idx[j]+k];
    for (int j=ptr[i]; j<ptr[i+1]; ++j)
      for (int k=0; k<B; ++k) out[B*idx[j]+k] += d[j]*aux[k];
  }
}

ffi::Error produto(Real d, Inteiro idx, Inteiro ptr, Real x, ffi::Result<Real> out) {
  const auto shape=x.dimensions();
  if (shape.size()!=2 || shape[0]+1!=ptr.element_count() ||
      d.element_count()!=idx.element_count()) return ffi::Error::InvalidArgument("Forma CSR");
  switch (shape[1]) {
#define LOTE(B) case B: aplicar<B>(d.typed_data(),idx.typed_data(),ptr.typed_data(), \
                  x.typed_data(),out->typed_data(),shape[0]); break
    LOTE(1); LOTE(2); LOTE(3); LOTE(4); LOTE(5); LOTE(8); LOTE(10); LOTE(16);
    default: return ffi::Error::InvalidArgument("Lote sem especialização");
#undef LOTE
  }
  return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(produto_c4, produto,
  ffi::Ffi::Bind().Arg<Real>().Arg<Inteiro>().Arg<Inteiro>().Arg<Real>().Ret<Real>());
