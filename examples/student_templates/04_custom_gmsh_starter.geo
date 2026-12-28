// OK (ok-cfd) Clean-Room Gmsh 2D Starter Template
// Export ASCII Gmsh v4.1 mesh for ok-cfd:
//   gmsh 04_custom_gmsh_starter.geo -2 -format msh41 -o custom_channel.msh
//
// Then open custom_channel.msh in ok-cfd GUI ("Load .msh") and assign BCs directly,
// or reference it from a CaseSpec .json file.

// --- Geometry parameters (SI units: meters) ---
L  = 0.20;   // Channel length [m]
H  = 0.02;   // Channel height [m]
nx = 40;     // Number of cells along X
ny = 16;     // Number of cells along Y

// --- Corner points ---
Point(1) = {0, 0, 0};
Point(2) = {L, 0, 0};
Point(3) = {L, H, 0};
Point(4) = {0, H, 0};

// --- Edges ---
Line(1) = {4, 1}; // inlet
Line(2) = {2, 3}; // outlet
Line(3) = {1, 2}; // bottom_wall
Line(4) = {3, 4}; // top_wall

// --- Surface ---
Curve Loop(1) = {3, 2, 4, 1};
Plane Surface(1) = {1};

// --- Structured quad mesh ---
Transfinite Curve {1, 2} = ny + 1;
Transfinite Curve {3, 4} = nx + 1;
Transfinite Surface {1};
Recombine Surface {1};

// --- Named Physical Groups (auto-detected by ok-cfd Custom BC Editor) ---
Physical Curve("inlet")       = {1};
Physical Curve("outlet")      = {2};
Physical Curve("bottom_wall") = {3};
Physical Curve("top_wall")    = {4};
Physical Surface("fluid")     = {1};

Mesh.MshFileVersion = 4.1;
Mesh.Binary = 0;
