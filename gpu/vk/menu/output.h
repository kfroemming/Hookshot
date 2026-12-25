// Output resolution and scaled render size for upscaler warm-up (vk_menu.cpp, vk_fsr4.cpp).
#pragma once

#include <cstdint>
#include <utility>

namespace mkwvk {

std::pair<uint32_t, uint32_t> menu_shown_output_pair();
void menu_game_size_out(float scale, uint32_t& w, uint32_t& h);

namespace menu_out_bridge {
inline std::pair<uint32_t, uint32_t> shown_output() { return menu_shown_output_pair(); }
inline void game_size(float scale, uint32_t& w, uint32_t& h) { menu_game_size_out(scale, w, h); }
}  // namespace menu_out_bridge
using namespace menu_out_bridge;

}  // namespace mkwvk
