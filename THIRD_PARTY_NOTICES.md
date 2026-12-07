# Third-Party Notices

This research implementation contains or depends on components from the
following projects. Their original licenses and notices continue to apply to
those components.

- **OpenAI CLIP** (`clip/`): adapted from the OpenAI CLIP implementation,
  distributed under the MIT License. Upstream: <https://github.com/openai/CLIP>.
  The preserved license is `third_party_licenses/OPENAI_CLIP_LICENSE.txt`.
- **MaPLe** (multimodal prompt-learning structure): the trainer follows the
  public MaPLe implementation. Upstream:
  <https://github.com/muzairkhattak/multimodal-prompt-learning>. The preserved
  license is `third_party_licenses/MAPLE_LICENSE.txt`.
- **Dassl.pytorch** (training engine, data manager, optimizer and scheduler):
  required as an external dependency and distributed upstream under the MIT
  License. Upstream: <https://github.com/KaiyangZhou/Dassl.pytorch>. The
  preserved license is `third_party_licenses/DASSL_LICENSE.txt`.

Dataset images, pretrained CLIP weights, and OOD benchmark data are not
redistributed in this package. Users must obtain them under their respective
terms.
