{
  description = "Python environment for generating ECI vs. compute spend blog post charts";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs:
        let
          pythonEnv = pkgs.python3.withPackages (ps: with ps; [
            numpy
            scipy
            pandas
            matplotlib
            seaborn
            pillow
          ]);
        in
        {
          default = pkgs.mkShell {
            packages = [
              pythonEnv
            ];

            shellHook = ''
              export MPLBACKEND=Agg
            '';
          };
        });
    };
}
