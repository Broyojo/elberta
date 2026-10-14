// Gemma 4 support (converter side); engine in gemma4_engine.cc (TODO)
#include <stdexcept>
#include <string>

#include "fileio.h"
#include "json.h"

using namespace nl;

void convert_gemma4(const std::string &dir, const Json &hf, NlWriter &w, const std::string &wtype,
                    const std::string &lm_head, const std::string &embed, bool q4_search) {
  (void)dir; (void)hf; (void)w; (void)wtype; (void)lm_head; (void)embed; (void)q4_search;
  throw std::runtime_error("gemma4 conversion not implemented yet");
}
