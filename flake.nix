{
  description = "Rust GPU queue, daemon and cooperative Python leases";
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    unit2nix = {
      url = "github:brittonr/unit2nix/bf5ab90a9e596247e42c4ef32aefc94b80ff095e";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };
  outputs = { self, nixpkgs, unit2nix }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forSystems = nixpkgs.lib.genAttrs systems;
    in {
      overlays.default = final: prev: {
        gpu-queue = final.callPackage ./package.nix { inherit unit2nix; };
        pythonPackagesExtensions = prev.pythonPackagesExtensions ++ [
          (pythonFinal: pythonPrev: {
            gpu-queue = pythonFinal.callPackage ./python-package.nix {
              gpu-queue = final.gpu-queue;
              inherit unit2nix;
            };
          })
        ];
      };
      packages = forSystems (system:
        let pkgs = import nixpkgs { inherit system; };
        in rec {
          gpu-queue = pkgs.callPackage ./package.nix { inherit unit2nix; };
          python = pkgs.python3Packages.callPackage ./python-package.nix {
            inherit gpu-queue unit2nix;
          };
          default = gpu-queue;
        });
      legacyPackages = forSystems (system:
        let gpu-queue = self.packages.${system}.gpu-queue;
        in {
          inherit (gpu-queue.passthru) ws test clippy;
        });
      checks = forSystems (system:
        let
          gpu-queue = self.packages.${system}.gpu-queue;
          python = self.packages.${system}.python;
        in {
          test-gpu-arbiter = gpu-queue.passthru.test.check."gpu-arbiter";
          test-gpu-switch-provider = gpu-queue.passthru.test.check."gpu-switch-provider";
          clippy = gpu-queue.passthru.clippy.allWorkspaceMembers;
          inherit python;
        });
      devShells = forSystems (system:
        let pkgs = import nixpkgs { inherit system; };
        in {
          default = pkgs.mkShell {
            packages = with pkgs; [
              cargo
              rustc
              rustfmt
              clippy
              gcc
              pkg-config
              maturin
              unit2nix.packages.${system}.default
              (python3.withPackages (ps: [ ps.pytest ]))
            ];
          };
        });
    };
}
