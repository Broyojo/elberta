#include <stdexcept>
#include "engine.h"
namespace nl {
std::unique_ptr<Engine> make_gemma4(const NlModel &m, const EngineOpts &o) {
  (void)m; (void)o;
  throw std::runtime_error("gemma4 engine not implemented yet");
}
}  // namespace nl
