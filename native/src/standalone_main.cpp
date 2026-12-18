// VTool Standalone shell — v6.5.1.0
// Placeholder entry for Dear ImGui / modern native UI.
// Full UI lands incrementally; CLI surface stays fully functional.

#include <iostream>
#include <string>

#ifndef VTOOL_STANDALONE
#define VTOOL_STANDALONE 1
#endif

int main(int argc, char** argv) {
  std::cout << "VTool Standalone 6.5.1.0\n";
  std::cout << "Native C++ shell (Dear ImGui integration point)\n";
  std::cout << "Subject/scene reverse search · dual-stack ML+Deep-RL\n";
  std::cout << "No facial recognition — objects, scene, presence only.\n";

  if (argc > 1) {
    std::string a = argv[1];
    if (a == "--version" || a == "-V") {
      std::cout << "6.5.1.0\n";
      return 0;
    }
    if (a == "--help" || a == "-h") {
      std::cout << "Usage: vtool_standalone [--version|--help]\n";
      std::cout << "Full GUI: enable Dear ImGui build options (see native/README.md)\n";
      return 0;
    }
  }

  std::cout << "GUI not linked in this build — use Python/Electron frontend or enable ImGui.\n";
  return 0;
}
