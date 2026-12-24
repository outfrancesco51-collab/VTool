# Homebrew formula sketch for VTool (tap this file or publish a tap).
#   brew install --build-from-source packaging/homebrew/vtool.rb
class Vtool < Formula
  desc "Open-source AI video finder — dual-stack RL+ML, local vision"
  homepage "https://github.com/outfrancesco51-collab/VTool"
  url "https://github.com/outfrancesco51-collab/VTool/archive/refs/tags/v6.5.1.0.tar.gz"
  # sha256 "REPLACE_ON_RELEASE"
  license "MIT"
  head "https://github.com/outfrancesco51-collab/VTool.git", branch: "v6.5.1.0"

  depends_on "python@3.12"
  depends_on "rust" => :optional

  def install
    virtualenv_install_with_resources if respond_to?(:virtualenv_install_with_resources)
    libexec.install Dir["*"]
    (bin/"vtool").write_env_script Language::Python.system_python_bin || Formula["python@3.12"].opt_bin/"python3",
      libexec/"vtool_launcher.py", :PYTHONPATH => libexec
  end

  test do
    system bin/"vtool", "--version"
  end
end
