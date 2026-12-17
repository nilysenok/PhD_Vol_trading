# Independent sealer fixture path normalization

The first invented closure fixture used the macOS /var temporary-directory
alias while the sealer resolves dependencies to /private/var. Its deliberately
patched fake REPO therefore failed the within-root test. The fixture now
resolves its fake root too. No primary code, scope check or tolerance changed;
no real source/native/target file was opened.
