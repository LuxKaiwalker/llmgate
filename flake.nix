{
  description = "llmgate: Ollama-compatible gateway over llama.cpp's llama-server, tuned for this machine";

  # Same nixpkgs as the running system (nixos-26.05 channel), so CUDA and the driver match.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/ac588ef1c914865dad517b337ea0eb9694a4021c";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; config.allowUnfree = true; };
      llama-cpp = import ./nix/llama-cpp.nix { inherit pkgs; };
      python = pkgs.python313.withPackages (ps: with ps; [ aiohttp pytest pytest-asyncio ]);
      runtimePython = pkgs.python313.withPackages (ps: [ ps.aiohttp ]);
      src = pkgs.lib.cleanSource ./.;
      # The service: the gateway plus the llama-server it spawns. nvidia-smi comes from the system
      # (it must match the running driver), hence /run/current-system/sw/bin on PATH.
      llmgate = pkgs.writeShellApplication {
        name = "llmgate";
        runtimeInputs = [ runtimePython llama-cpp ];
        text = ''
          export PATH="$PATH:/run/current-system/sw/bin"
          export PYTHONPATH="${src}''${PYTHONPATH:+:$PYTHONPATH}"
          exec python -m llmgate "$@"
        '';
      };
    in {
      packages.${system} = { inherit llama-cpp llmgate; default = llmgate; };
      devShells.${system} = {
        default = pkgs.mkShell { packages = [ llama-cpp python ]; };
        test = pkgs.mkShell { packages = [ python ]; };   # gateway tests: no CUDA build needed
      };
    };
}
