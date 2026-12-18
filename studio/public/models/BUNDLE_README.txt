Painted portrait sculpture — bust on a turned socle
--------------------------------------------------
current_sculpt.obj     : unified bust, 170355 verts / 333213 tris (vertex colours + UVs)
current_sculpt.mtl     : PBR material library referencing textures/
current_sculpt.glb     : same scene as glTF 2.0 binary (textures embedded)
textures/       : 4096² skin albedo atlas, hair albedo, iris map
materials       : BlackCottonTee, EyeBrown, HairDarkBrown, SkinPhotogrammetric, SocleBasalt

The .obj needs the .mtl and the textures/ folder kept beside it.
The skin atlas is a 4096² UV bake of the repaired vertex colours;
the head is painted (lips, cheeks, brows, lid line, scalp) because the
multi-view photo projection that seeded it baked a shadow mass over
the whole face.  Re-run scripts/multiview_fusion_brain.py with the
subject photographs in references/ to project the real skin back on.
