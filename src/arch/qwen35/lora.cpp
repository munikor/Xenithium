// Xenithium · a LoRA adapter on the cards of the qwen35 runtime (arch/qwen35/lora.hpp).
#include "xenithium/arch/qwen35/lora.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/adapter.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::qwen35 {

namespace {

// Pad a [rows][cols] bf16 matrix to [rows_pad][cols_pad] (zero the extra rows / cols), row-major.
std::vector<uint16_t> pad2(const std::vector<uint16_t> &src, int rows, int cols, int rows_pad, int cols_pad) {
  std::vector<uint16_t> out(static_cast<size_t>(rows_pad) * cols_pad, 0);
  for (int r = 0; r < rows; ++r) std::copy_n(src.begin() + static_cast<ptrdiff_t>(r) * cols, cols, out.begin() + static_cast<ptrdiff_t>(r) * cols_pad);
  return out;
}
// Rows [r0, r0 + nrows) of a [.][cols] row-major matrix.
std::vector<uint16_t> rows_slice(const std::vector<uint16_t> &src, int cols, int r0, int nrows) {
  return {src.begin() + static_cast<ptrdiff_t>(r0) * cols, src.begin() + static_cast<ptrdiff_t>(r0 + nrows) * cols};
}
// Cols [c0, c0 + ncols) of a [rows][cols] row-major matrix -> [rows][ncols].
std::vector<uint16_t> cols_slice(const std::vector<uint16_t> &src, int rows, int cols, int c0, int ncols) {
  std::vector<uint16_t> out(static_cast<size_t>(rows) * ncols);
  for (int r = 0; r < rows; ++r) std::copy_n(src.begin() + static_cast<ptrdiff_t>(r) * cols + c0, ncols, out.begin() + static_cast<ptrdiff_t>(r) * ncols);
  return out;
}

// The slot's module in a layer's attention / MLP deltas.
kernels::LoraModule &module_of(kernels::GqaLora &attn, MlpLora &mlp, LoraSlot slot) {
  switch (slot) {
    case LoraSlot::q: return attn.q;
    case LoraSlot::k: return attn.k;
    case LoraSlot::v: return attn.v;
    case LoraSlot::o: return attn.o;
    case LoraSlot::gate: return mlp.gate;
    case LoraSlot::up: return mlp.up;
    case LoraSlot::down: return mlp.down;
  }
  throw std::logic_error("qwen35 lora: unknown slot");
}

bool any(const kernels::GqaLora &a) { return a.qkv() || a.o.present(); }
bool any(const MlpLora &m) { return m.gate_up() || m.down.present(); }

}  // namespace

LoraSet::LoraSet(Fabric &fab, const Config &cfg, const std::string &dir, int m_max) : fab_(fab), layers_(cfg.layers), m_max_(m_max) {
  if (m_max < 1) throw std::invalid_argument("qwen35 lora: m_max >= 1");
  const model::Adapter adapter = model::Adapter::open(dir, cfg.prefix + "layers.");
  plan_ = lora_plan(cfg, adapter, static_cast<int>(fab.size()));
  name_ = adapter.name(), base_model_ = adapter.base_model();
  const int C = plan_.cards, r = plan_.rank, r16 = plan_.rank16;

  // The per-card buffer layout: every placement's packed A then B (the same offsets on every card).
  struct Span {
    size_t a = 0, b = 0;
  };
  std::vector<Span> spans(plan_.at.size());
  size_t total = 0;
  for (size_t i = 0; i < plan_.at.size(); ++i) {
    const LoraPlacement &p = plan_.at[i];
    spans[i].a = total, total += static_cast<size_t>(r16) * p.k * 2;
    spans[i].b = total, total += static_cast<size_t>(p.n) * r16 * 2;
  }

  attn_.assign(static_cast<size_t>(C) * layers_, kernels::GqaLora{});
  mlp_.assign(static_cast<size_t>(C) * layers_, MlpLora{});
  scratch_.assign(static_cast<size_t>(C), kernels::LoraScratch{});
  try {
    std::vector<uint8_t *> base(static_cast<size_t>(C));
    for (int c = 0; c < C; ++c) owned_.push_back(base[static_cast<size_t>(c)] = static_cast<uint8_t *>(fab_.alloc(static_cast<size_t>(c), total)));
    // one staging buffer per card (the pack writes every byte); each tensor is read once and cut for every card
    std::vector<std::vector<uint8_t>> host(static_cast<size_t>(C), std::vector<uint8_t>(total));
    for (size_t i = 0; i < plan_.at.size(); ++i) {
      const LoraPlacement &p = plan_.at[i];
      const std::vector<uint16_t> a = pad2(adapter.read_bf16(*p.a), r, p.in, r16, p.in);    // [r16][in]
      const std::vector<uint16_t> b = pad2(adapter.read_bf16(*p.b), p.out, r, p.out, r16);  // [out][r16]
      for (int c = 0; c < C; ++c) {
        // by rows: A whole, B the card's output rows; by columns: A the card's input columns, B whole
        const std::vector<uint16_t> a_card = p.by_rows ? a : cols_slice(a, r16, p.in, c * p.k, p.k);
        const std::vector<uint16_t> b_card = p.by_rows ? rows_slice(b, r16, c * p.n, p.n) : b;
        uint8_t *h = host[static_cast<size_t>(c)].data();
        kernels::pack_dense_bf16(a_card.data(), r16, p.k, reinterpret_cast<uint16_t *>(h + spans[i].a));
        kernels::pack_dense_bf16(b_card.data(), p.n, r16, reinterpret_cast<uint16_t *>(h + spans[i].b));
        kernels::LoraModule &lm = module_of(attn_[at(c, p.layer)], mlp_[at(c, p.layer)], p.slot);
        lm.a = reinterpret_cast<const uint16_t *>(base[static_cast<size_t>(c)] + spans[i].a);
        lm.b = reinterpret_cast<const uint16_t *>(base[static_cast<size_t>(c)] + spans[i].b);
        lm.r16 = r16, lm.k = p.k, lm.n = p.n, lm.out_off = p.out_off, lm.scale = plan_.scale;
      }
    }
    for (int c = 0; c < C; ++c) fab_.copy(static_cast<size_t>(c)).copy(base[static_cast<size_t>(c)], host[static_cast<size_t>(c)].data(), total, true);  // blocking

    const size_t rows = static_cast<size_t>(LoraPlan::scratch_rows(m_max));
    for (int c = 0; c < C; ++c) {
      kernels::LoraScratch &sc = scratch_[static_cast<size_t>(c)];
      sc.r16 = r16, sc.n_max = plan_.n_max(), sc.rows = static_cast<int>(rows);
      owned_.push_back(sc.mid_f32 = static_cast<float *>(fab_.alloc(static_cast<size_t>(c), rows * r16 * 4)));
      owned_.push_back(sc.mid_b16 = static_cast<kernels::bf16 *>(fab_.alloc(static_cast<size_t>(c), rows * r16 * 2)));
      owned_.push_back(sc.delta = static_cast<float *>(fab_.alloc(static_cast<size_t>(c), rows * sc.n_max * 4)));
      for (int l = 0; l < layers_; ++l) attn_[at(c, l)].scratch = mlp_[at(c, l)].scratch = &sc;
    }
  } catch (...) {
    for (void *p : owned_) fab_.release(p);
    throw;
  }
  for (LoraPlacement &p : plan_.at) p.a = p.b = nullptr;  // the adapter (and its tensor list) ends with this scope
}

LoraSet::~LoraSet() {
  for (void *p : owned_) fab_.release(p);
}

const kernels::GqaLora *LoraSet::attn(int card, int layer) const { return any(attn_[at(card, layer)]) ? &attn_[at(card, layer)] : nullptr; }
const MlpLora *LoraSet::mlp(int card, int layer) const { return any(mlp_[at(card, layer)]) ? &mlp_[at(card, layer)] : nullptr; }
// (every card carries the same modules: card 0 answers for all)
bool LoraSet::reads_attn_input(int layer) const { return attn_[at(0, layer)].qkv(); }
bool LoraSet::reads_mlp_input(int layer) const { return mlp_[at(0, layer)].gate_up(); }

}  // namespace xenithium::arch::qwen35
