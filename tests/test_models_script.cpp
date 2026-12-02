// Xenithium · gate for scripts/download-model.sh: what it refuses, the folder it picks, and the
// one thing it must never do — report a folder of git-LFS pointers as a downloaded checkpoint.
// Host only, no network: PATH holds only the stub folder (no hf, no coreutils by accident), and a
// stub `git` stands in for the clone fallback by writing a pointer file — or real bytes, when the
// run says git-lfs is installed.
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "proc.hpp"

using namespace xenithium::launch;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

bool has(const std::string &hay, const std::string &needle) { return hay.find(needle) != std::string::npos; }

void write(const std::string &path, const std::string &text) { std::ofstream(path) << text; }

std::string read(const std::string &path) {
  std::ifstream f(path);
  std::ostringstream s;
  s << f.rdbuf();
  return s.str();
}

bool exists(const std::string &path) { return access(path.c_str(), F_OK) == 0; }

const char *kPointer = "version https://git-lfs.github.com/spec/v1";

// The stub git: `clone` lays a checkpoint folder whose only weight is a git-LFS pointer,
// `lfs version` answers only when GIT_LFS_STUB names a version (what git does when git-lfs is
// installed) and `lfs pull` replaces the pointers with real bytes.
const char *kStubGit = R"STUB(#!/usr/bin/env bash
sub=""
for a in "$@"; do case $a in clone|lfs|version|pull) sub="$sub $a";; esac; done
case $sub in
  *clone*)
    dest=${@: -1}
    mkdir -p "$dest/.git"
    printf 'ref: refs/heads/main\n' > "$dest/.git/HEAD"
    printf '{ "model_type": "stub" }\n' > "$dest/config.json"
    printf '{}\n' > "$dest/tokenizer.json"
    printf '%s\noid sha256:%s\nsize 4096\n' "$STUB_POINTER" \
      aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa > "$dest/model.safetensors"
    printf 'stub git: cloned\n' ;;
  *"lfs version"*)
    [[ -n ${GIT_LFS_STUB:-} ]] || { echo "git: 'lfs' is not a git command." >&2; exit 1; }
    printf 'git-lfs/%s (stub)\n' "$GIT_LFS_STUB" ;;
  *"lfs pull"*)
    d=.
    [[ $1 == -C ]] && d=$2
    for f in "$d"/*.safetensors; do printf 'REALWEIGHTBYTES' > "$f"; done
    printf 'stub git: pulled\n' ;;
esac
exit 0
)STUB";

// What the helper runs besides git. PATH holds only the stub folder, which is what keeps the real
// hf out of the run, so every tool it uses has to be reachable from there.
const std::vector<std::string> kTools = {"bash",   "env",     "dirname", "basename", "ls",   "mkdir",
                                         "rm",     "find",    "head",    "grep",     "wc",   "tr",
                                         "cat",    "sed",     "printf",  "sort",     "mktemp", "date"};

bool prepare_stub_dir(const std::string &bin, std::string *err) {
  if (mkdir(bin.c_str(), 0755) != 0) {
    *err = "mkdir " + bin;
    return false;
  }
  write(bin + "/git", kStubGit);
  chmod((bin + "/git").c_str(), 0755);
  for (const std::string &tool : kTools) {
    bool linked = false;
    for (const char *dir : {"/usr/bin/", "/bin/", "/usr/local/bin/"}) {
      const std::string src = std::string(dir) + tool;
      if (access(src.c_str(), X_OK) == 0) {
        linked = symlink(src.c_str(), (bin + "/" + tool).c_str()) == 0;
        break;
      }
    }
    if (!linked) {
      *err = "no " + tool + " to link into the stub PATH";
      return false;
    }
  }
  return true;
}

struct Run {
  int status = -1;
  std::string out;  // stdout and stderr together, as the user reads them
};

// One call of the helper. `repo` empty = no arguments at all; `local` empty = one argument. An
// empty value in env means the variable is not exported, which is how the folder precedence is
// exercised: the script's own defaults must be the only thing left.
Run call(const std::string &root, const std::string &bin, const std::string &home, const std::string &models,
         const std::string &repo, const std::string &local, std::map<std::string, std::string> env) {
  std::map<std::string, std::string> e = {{"PATH", bin},
                                          {"HOME", home},
                                          {"MODELS_DIR", models},
                                          {"STUB_POINTER", kPointer},
                                          {"GIT_LFS_STUB", ""},
                                          {"XEN_MODELS_DIR", ""}};
  for (const auto &[k, v] : env) e[k] = v;
  std::vector<std::pair<std::string, std::string>> pairs;
  for (const auto &[k, v] : e)
    if (!v.empty()) pairs.emplace_back(k, v);
  std::vector<std::string> argv = {"bash", "scripts/download-model.sh"};
  if (!repo.empty()) argv.push_back(repo);
  if (!local.empty()) argv.push_back(local);
  const RunResult r = run_capture(argv, pairs, root, 20000);
  return {r.status, r.out + r.err};
}

}  // namespace

int main() {
  const std::string root = XEN_SOURCE_DIR;
  std::string tmpl = "/tmp/xenithium-models-XXXXXX";
  if (!mkdtemp(&tmpl[0])) {
    expect(false, "mkdtemp");
    return 1;
  }
  const std::string t = tmpl, bin = t + "/bin", home = t + "/home", models = t + "/models";
  std::string err;
  const bool ready = prepare_stub_dir(bin, &err) && mkdir(home.c_str(), 0755) == 0 && mkdir(models.c_str(), 0755) == 0;
  if (!ready) {
    expect(false, "stub PATH ready: " + err);
    std::printf("FAIL: 1 failure(s)\n");
    return 1;
  }
  auto run = [&](const std::string &repo, const std::string &local,
                 std::map<std::string, std::string> env = {}) { return call(root, bin, home, models, repo, local, env); };

  // What comes off the command line is refused before it can reach a path or a URL.
  Run r = run("", "");
  expect(r.status == 1 && has(r.out, "usage: download-model.sh"), "download-model: no arguments prints the usage");
  r = run("../etc/passwd", "");
  expect(r.status == 1 && has(r.out, "not a Hugging Face repo id") && has(r.out, "../etc/passwd"),
         "download-model: a repo id that is not org/name is refused by name");
  r = run("Some Org", "");
  expect(r.status == 1 && has(r.out, "not a Hugging Face repo id"), "download-model: a repo id with a space is refused");
  r = run("Some/Org", "../escape");
  expect(r.status == 1 && has(r.out, "single folder name") && has(r.out, "../escape"),
         "download-model: a local name that would leave the models folder is refused by name");
  r = run("Some/Org", "a b");
  expect(r.status == 1 && has(r.out, "single folder name"), "download-model: a local name with a space is refused");
  r = run("Some/Org", "x", {{"MODELS_DIR", "relative/path"}});
  expect(r.status == 1 && has(r.out, "must be an absolute path"),
         "download-model: a relative models folder is refused (the script starts from the repository root)");

  // The folder it writes to: MODELS_DIR, else the launcher's exported XEN_MODELS_DIR, else
  // ~/models. The clone refuses itself on the pointer afterwards, so the destination is read from
  // the line the script prints before it fetches anything.
  auto destination = [&](const std::string &name, std::map<std::string, std::string> env) {
    const Run d = run("Some/Org", name, env);
    const size_t at = d.out.find("-> ");
    return at == std::string::npos ? std::string("<none>") : d.out.substr(at + 3, d.out.find('\n', at) - at - 3);
  };
  // A name of its own per case: the guard against a destination that already has files would
  // otherwise answer before the script names the folder.
  std::string got = destination("win", {{"MODELS_DIR", models}, {"XEN_MODELS_DIR", t + "/launcher"}});
  expect(got == models + "/win", "download-model: MODELS_DIR wins over XEN_MODELS_DIR (got " + got + ")");
  got = destination("launcher", {{"MODELS_DIR", ""}, {"XEN_MODELS_DIR", t + "/launcher"}});
  expect(got == t + "/launcher/launcher", "download-model: an exported XEN_MODELS_DIR is the folder to write to (got " + got + ")");
  got = destination("tilde", {{"MODELS_DIR", ""}, {"XEN_MODELS_DIR", "~/launcher-models"}});
  expect(got == home + "/launcher-models/tilde", "download-model: a ~ in the folder is expanded (got " + got + ")");
  got = destination("home", {{"MODELS_DIR", ""}, {"XEN_MODELS_DIR", ""}});
  expect(got == home + "/models/home", "download-model: with neither set the folder is ~/models (got " + got + ")");

  // A folder that already holds files is left alone.
  mkdir((models + "/taken").c_str(), 0755);
  write(models + "/taken/config.json", "{}\n");
  r = run("Some/Org", "taken");
  expect(r.status == 1 && has(r.out, "already has files"), "download-model: a destination with files is refused, not overwritten");

  // The fallback branch: no hf and no huggingface-cli on PATH, so the stub git clones.
  r = run("Some/Org", "nolfs");
  expect(has(r.out, "neither hf nor huggingface-cli found"),
         "download-model: the fallback names both tools it looked for (got: " + r.out.substr(0, 100) + ")");
  expect(r.status != 0 && !has(r.out, "done."), "download-model: a clone that left git-LFS pointers is not reported as done");
  expect(has(r.out, "git-LFS pointer files instead of the weights") && has(r.out, "git-lfs"),
         "download-model: the refusal names the pointers and git-lfs as the fix");
  expect(has(read(models + "/nolfs/model.safetensors"), kPointer),
         "download-model: the pointer is left in place for the pull, not deleted with the folder");

  // With git-lfs the same clone ends with real weights and no repository left behind.
  r = run("Some/Org", "withlfs", {{"GIT_LFS_STUB", "3.7.0"}});
  const std::string pulled = read(models + "/withlfs/model.safetensors");
  expect(r.status == 0 && has(r.out, "done."), "download-model: with git-lfs the clone ends as done");
  expect(!has(pulled, kPointer) && has(pulled, "REALWEIGHTBYTES"), "download-model: the weight holds the pulled bytes");
  expect(!exists(models + "/withlfs/.git"), "download-model: the clone's .git is dropped once the weights are real");

  std::string cmd = "rm -rf '" + t + "'";
  (void)!std::system(cmd.c_str());
  std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
