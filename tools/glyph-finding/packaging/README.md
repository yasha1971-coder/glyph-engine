# Source and accepted asset identity

All22 delivered source/text/data members in this directory match the accepted glyph05-user-linux-x86_64.tar.gz byte-for-byte. The two generated archive members are FILES.json and SOURCE_COMMIT.json. SOURCE_ASSET_MAP.json records the mapping.

The archive deliberately retains tested snapshot cf8e8bd3e36eee10c8d0fb91d065dd61dc343cab. The release tag points to this clean source addition on the already public GLYPH parent; it does not import the private test repository or change the accepted download.

Run python3 packaging/build_user_archive.py --output NEW_DIRECTORY to reproduce the accepted180753-byte archive and checksum. No compilation, network or experiment folders are needed. The reproducibility recipe pins the original generated source metadata rather than substituting the release tag commit.
