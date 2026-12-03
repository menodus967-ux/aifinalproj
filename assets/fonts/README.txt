Fonts used by agents/posters.py to put real text on posters.

Fraunces (Bold, SemiBold) and Nunito Sans (Regular, Bold), latin subset.
Both are licensed under the SIL Open Font License 1.1 (see OFL-Fraunces.txt and OFL-NunitoSans.txt), which allows bundling
and redistribution. Source: the @fontsource/fraunces and @fontsource/nunito-sans 5.3.0 npm packages (WOFF2), converted to TTF
with fontTools so Pillow can read them on any system.
If these files are missing, posters fall back to DejaVu Sans (installed on Raspberry Pi OS), then to Pillow's built-in font.
