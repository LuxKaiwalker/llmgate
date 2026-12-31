# llama.cpp built for this machine only: CUDA for the RTX 2080 Ti (sm_75 / Turing) and the CPU
# backend for the Ryzen 7 3800X (Zen 2, AVX2). Pinned to an upstream build tag; bump `version` and
# the two hashes together (set them to lib.fakeHash, build, copy the hashes from the error).
{ pkgs, lib ? pkgs.lib }:
let
  version = "13858";
  src = pkgs.fetchFromGitHub {
    owner = "ggml-org";
    repo = "llama.cpp";
    tag = "b${version}";
    hash = "sha256-BuhtU4pzTMTenYNWFUyIxfEL8p2rSTyx9ZQIlZIrHWw=";
    leaveDotGit = true;
    postFetch = ''
      git -C "$out" rev-parse --short HEAD > $out/COMMIT
      find "$out" -name .git -print0 | xargs -0 rm -rf
    '';
  };
in
(pkgs.llama-cpp.override { cudaSupport = true; }).overrideAttrs (old: {
  inherit version src;
  # No web UI: the gateway is the only client. Drops the npm build (and its network-fetched deps).
  npmDeps = null;
  nativeBuildInputs = lib.filter (p: !(lib.elem (lib.getName p) [ "nodejs" "npm-config-hook" ])) old.nativeBuildInputs;
  preConfigure = ''
    prependToVar cmakeFlags "-DLLAMA_BUILD_COMMIT:STRING=$(cat COMMIT)"
  '';
  # newer ggml-cuda queries free VRAM through NVML (used by the memory-fit step)
  buildInputs = old.buildInputs ++ [ pkgs.cudaPackages.cuda_nvml_dev ];
  cmakeFlags = (lib.filter (f: !(lib.hasPrefix "-DGGML_NATIVE" f) && !(lib.hasPrefix "-DCMAKE_CUDA_ARCHITECTURES" f)) old.cmakeFlags) ++ [
    "-DCMAKE_CUDA_ARCHITECTURES=75"   # Turing only: smaller, faster build, no PTX JIT
    "-DGGML_NATIVE=OFF"
    "-DGGML_AVX=ON" "-DGGML_AVX2=ON" "-DGGML_FMA=ON" "-DGGML_F16C=ON" "-DGGML_BMI2=ON"
    "-DGGML_AVX512=OFF"               # Zen 2 has none
    "-DGGML_CUDA_FA_ALL_QUANTS=ON"    # flash attention for every K/V cache type (q8_0, q4_0, mixed)
    "-DLLAMA_BUILD_UI=OFF" "-DLLAMA_USE_PREBUILT_UI=OFF"
  ];
  env = (old.env or { }) // { NIX_CFLAGS_COMPILE = "-march=znver2 -mtune=znver2"; };
})
