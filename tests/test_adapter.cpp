// LoRA adapter gate (host): the PEFT directory reader (model::Adapter: config refusals, tensor names, shapes, the
// values as bf16) and the qwen35 runtime's placement of its targets (arch::qwen35::lora_plan) on one and two cards.
// No device: everything a bad adapter can get wrong before a load is refused here, by name.
#include <algorithm>

#include "lora_fixture.hpp"
#include "xenithium/arch/qwen35/lora_plan.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/model/adapter.hpp"

using namespace lora_fixture;
namespace model = xenithium::model;
namespace q35 = xenithium::arch::qwen35;

int main() {
  try {
    const Geom g;
    const q35::Config cfg = g.config();
    const fs::path base = tmpdir("adapter");
    int dir = 0;
    auto next = [&] { return base / std::to_string(dir++); };
    const std::string q = kPeft + "0.self_attn.q_proj";
    const std::vector<Tensor> q_pair = {{q + ".lora_A.weight", {16, 64}, {}}, {q + ".lora_B.weight", {32, 16}, {}}};

    // ---- adapter_config.json: what is not a plain LoRA is refused, naming the key ------------------------------------
    {
      struct Bad {
        const char *what, *config, *names;
      };
      for (const Bad &b : {Bad{"no peft_type", R"({"r":16,"lora_alpha":32})", "peft_type"},
                           Bad{"peft_type not LORA", R"({"peft_type":"ADALORA","r":16,"lora_alpha":32})", "peft_type"},
                           Bad{"no r", R"({"peft_type":"LORA","lora_alpha":32})", " r "},
                           Bad{"r = 0", R"({"peft_type":"LORA","r":0,"lora_alpha":32})", " r "},
                           Bad{"no lora_alpha", R"({"peft_type":"LORA","r":16})", "lora_alpha"},
                           Bad{"use_dora", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"use_dora":true})", "use_dora"},
                           Bad{"use_rslora", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"use_rslora":true})", "use_rslora"},
                           Bad{"bias", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"bias":"all"})", "bias"},
                           Bad{"modules_to_save", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"modules_to_save":["lm_head"]})", "modules_to_save"},
                           Bad{"rank_pattern", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"rank_pattern":{"q_proj":8}})", "rank_pattern"},
                           Bad{"alpha_pattern", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"alpha_pattern":{"q_proj":8}})", "alpha_pattern"},
                           Bad{"fan_in_fan_out", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"fan_in_fan_out":true})", "fan_in_fan_out"},
                           Bad{"not JSON", R"({"peft_type":)", "adapter_config.json"}}) {
        const fs::path d = next();
        write_dir(d, b.config, q_pair);
        std::string msg;
        const bool t = throws([&] { model::Adapter::open(d.string(), kLayers); }, &msg);
        expect(t && msg.find(b.names) != std::string::npos, std::string("config: ") + b.what + " is refused by name (" + msg + ")");
      }
      const fs::path d = next();  // the keys a plain adapter writes, all off
      write_dir(d, config_json(16, 32, R"("alpha_pattern":{},"fan_in_fan_out":false,"lora_bias":false,"layer_replication":null)"), q_pair);
      expect(!throws([&] { model::Adapter::open(d.string(), kLayers); }), "config: the off values of every checked key are accepted");
      expect(throws([&] { model::Adapter::open((base / "absent").string(), kLayers); }), "config: a directory without adapter_config.json throws");
    }

    // ---- tensors: every one is a lora_A / lora_B of a decoder layer's module, F32, with the config's rank ------------
    {
      struct Bad {
        const char *what;
        std::vector<Tensor> tensors;
      };
      for (const Bad &b : {Bad{"A of rank r + 1", {{q + ".lora_A.weight", {17, 64}, {}}, {q + ".lora_B.weight", {32, 16}, {}}}},
                           Bad{"B of rank r + 1", {{q + ".lora_A.weight", {16, 64}, {}}, {q + ".lora_B.weight", {32, 17}, {}}}},
                           Bad{"A without B", {{q + ".lora_A.weight", {16, 64}, {}}}},
                           Bad{"B without A", {{q + ".lora_B.weight", {32, 16}, {}}}},
                           Bad{"a tensor outside the decoder layers",
                               {q_pair[0], q_pair[1], {"base_model.model.model.language_model.embed_tokens.lora_embedding_A", {16, 64}, {}}}},
                           Bad{"a tensor that is no lora_A / lora_B", {q_pair[0], q_pair[1], {kPeft + "0.self_attn.q_proj.lora_magnitude_vector", {32, 1}, {}}}},
                           Bad{"an F16 matrix", {{q + ".lora_A.weight", {16, 64}, {}, "F16"}, {q + ".lora_B.weight", {32, 16}, {}}}},
                           Bad{"no tensors", {}}}) {
        const fs::path d = next();
        write_dir(d, config_json(16, 32), b.tensors);
        std::string msg;
        const bool t = throws([&] { model::Adapter::open(d.string(), kLayers); }, &msg);
        expect(t, std::string("tensors: ") + b.what + " throws (" + msg + ")");
      }
    }

    // ---- the whole adapter: identity, targets, values ----------------------------------------------------------------
    const int rank = 12, alpha = 24;  // rank 12: padded to 16 on the cards
    const fs::path whole = next();
    write_adapter(whole, g, rank, alpha, false);
    const model::Adapter ad = model::Adapter::open(whole.string(), kLayers);
    expect(ad.rank() == rank && ad.scale() == 2.0f && ad.base_model() == "test-base", "adapter: rank, scale = lora_alpha / r, base model");
    expect(ad.name() == whole.filename().string(), "adapter: named after its directory");
    expect(ad.targets().size() == 10, "adapter: 7 targets on the attention layer + 3 on the GDN layer's MLP");
    {
      bool sorted = true, shapes = true;
      for (size_t i = 0; i < ad.targets().size(); ++i) {
        const model::LoraTarget &t = ad.targets()[i];
        if (i && std::pair(ad.targets()[i - 1].layer, ad.targets()[i - 1].module) >= std::pair(t.layer, t.module)) sorted = false;
        shapes = shapes && t.a && t.b && t.a->dim(0) == rank && t.b->dim(1) == rank;
      }
      expect(sorted && shapes, "adapter: targets by layer then module, each with its A [r][in] and B [out][r]");
      const Mod gate = all_mods(g)[4];
      const auto it = std::find_if(ad.targets().begin(), ad.targets().end(), [](const model::LoraTarget &t) { return t.layer == 1 && t.module == "mlp.gate_proj"; });
      expect(it != ad.targets().end() && ad.read_bf16(*it->b) == bf16_of(full_b(gate, 1, rank, false)), "adapter: a B matrix reads back as its F32 values rounded to bf16");
    }

    // ---- the qwen35 placement, one and two cards ---------------------------------------------------------------------
    for (const int C : {1, 2}) {
      const q35::LoraPlan plan = q35::lora_plan(cfg, ad, C);
      const std::string on = " (" + std::to_string(C) + " card" + (C > 1 ? "s)" : ")");
      expect(plan.cards == C && plan.rank == rank && plan.rank16 == 16 && plan.scale == 2.0f && plan.at.size() == 10, "plan: rank padded to 16, every target placed" + on);
      bool ok = true, ordered = true;
      size_t bytes = 0;
      for (size_t i = 0; i < plan.at.size(); ++i) {
        const q35::LoraPlacement &p = plan.at[i];
        if (i && std::pair(plan.at[i - 1].layer, plan.at[i - 1].slot) >= std::pair(p.layer, p.slot)) ordered = false;
        const bool rows = p.slot != q35::LoraSlot::o && p.slot != q35::LoraSlot::down;
        // the target row a slot's delta starts in: q | k | v and gate | up are one row per card
        const int off = p.slot == q35::LoraSlot::k ? g.q_n() / C : p.slot == q35::LoraSlot::v ? (g.q_n() + g.k_n()) / C : p.slot == q35::LoraSlot::up ? g.inter / C : 0;
        ok = ok && p.by_rows == rows && p.k == (rows ? p.in : p.in / C) && p.n == (rows ? p.out / C : p.out) && p.out_off == off && p.a && p.b;
        bytes += (16ull * static_cast<size_t>(p.k) + static_cast<size_t>(p.n) * 16ull) * 2;
      }
      expect(ok, "plan: row-split slots keep A whole and B's rows / C at the section offset, column-split slots A's columns / C and B whole" + on);
      expect(ordered, "plan: by layer, then slot" + on);
      expect(plan.weight_bytes() == bytes, "plan: the packed bytes per card" + on);
      const size_t rows = static_cast<size_t>(std::max(xenithium::kernels::kMaxShape, 100));
      expect(plan.scratch_bytes(100) == rows * 16 * 6 + rows * static_cast<size_t>(plan.n_max()) * 4 && q35::LoraPlan::scratch_rows(4) == xenithium::kernels::kMaxShape,
             "plan: the scratch holds a prompt chunk's rows and never under a decode step's largest shape" + on);
    }

    // ---- what the runtime cannot place is refused, naming the tensor -------------------------------------------------
    {
      struct Bad {
        const char *what, *names;
        std::vector<Tensor> tensors;
      };
      const std::string gdn_q = kPeft + "1.self_attn.q_proj", far = kPeft + "99.mlp.gate_proj", lin = kPeft + "1.linear_attn.in_proj_qkv";
      for (const Bad &b : {Bad{"an attention module on a GDN layer", "not a full-attention layer", {{gdn_q + ".lora_A.weight", {16, 64}, {}}, {gdn_q + ".lora_B.weight", {32, 16}, {}}}},
                           Bad{"a layer past the model", "past the model", {{far + ".lora_A.weight", {16, 64}, {}}, {far + ".lora_B.weight", {64, 16}, {}}}},
                           Bad{"a module without an adapter path", "linear_attn.in_proj_qkv", {{lin + ".lora_A.weight", {16, 64}, {}}, {lin + ".lora_B.weight", {64, 16}, {}}}},
                           Bad{"A with the wrong input width", "input columns", {{q + ".lora_A.weight", {16, 48}, {}}, {q + ".lora_B.weight", {32, 16}, {}}}},
                           Bad{"B with the wrong output width", "output rows", {{q + ".lora_A.weight", {16, 64}, {}}, {q + ".lora_B.weight", {48, 16}, {}}}}}) {
        const fs::path d = next();
        write_dir(d, config_json(16, 32), b.tensors);
        const model::Adapter bad = model::Adapter::open(d.string(), kLayers);
        std::string msg;
        const bool t = throws([&] { q35::lora_plan(cfg, bad, 2); }, &msg);
        expect(t && msg.find(b.names) != std::string::npos, std::string("plan: ") + b.what + " is refused by name (" + msg + ")");
      }
      Geom odd = g;  // a section that does not split over two cards in 16-column tiles
      odd.inter = 48;
      const fs::path d = next();
      write_adapter(d, odd, 16, 32, true);
      const model::Adapter a48 = model::Adapter::open(d.string(), kLayers);
      expect(!throws([&] { q35::lora_plan(odd.config(), a48, 1); }) && throws([&] { q35::lora_plan(odd.config(), a48, 2); }),
             "plan: a slice that is not whole 16-column tiles on two cards is refused, one card places it");
    }

    fs::remove_all(base);
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
