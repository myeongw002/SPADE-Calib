"""Instrument only the local multiscale audit image, never the fit image."""
from pathlib import Path

def patch(s):
    def edit(old,new):
        nonlocal s
        if s.count(old)!=1:
            raise ValueError('Source mismatch: '+old)
        s=s.replace(old,new)
    edit('std::tuple<bool, double> ComputeAlignmentDist(','''
struct Anchor {
    Eigen::Vector3d camera, lidar, normal;
    bool plane;
};
struct Edge {
    Eigen::Vector3d lidar;
    Eigen::Matrix4d relative;
    double fx,fy,cx,cy,u,v,w,h;
};
struct Motion { Eigen::Isometry3d lidar; Eigen::Matrix4d camera; };
static std::vector<Anchor> anchors;
static std::vector<Edge> edges;
static std::vector<Motion> motions;
static bool capture=false;
static const char* probe=nullptr;
std::tuple<bool, double> ComputeAlignmentDist(''')
    edit('const bool use_plane=true)', 'Anchor &a, const bool use_plane=true)')
    edit('double pt2pt_dist =','a.lidar=nn_pt; a.normal.setZero();\n    double pt2pt_dist =')
    edit('double pt2pl_dist =','a.normal=normal;\n        double pt2pl_dist =')
    edit('MapRefPose = Tcl.inverse()', 'Anchor a; a.camera=MapRefPose;\n                MapRefPose = Tcl.inverse()')
    edit('iba_params.min_diff_dist, iba_params.use_plane);','iba_params.min_diff_dist, a, iba_params.use_plane);')
    edit('corr_3d_3d_err += dist;', '''if(capture){a.plane=is_planefit; anchors.push_back(a);}
                        corr_3d_3d_err += dist;''')
    edit('Ccnt++;','if(capture) motions.push_back({Tl,Tc});\n            Ccnt++;')
    edit('corr_3d_2d_err += dist;', '''if(capture) edges.push_back({PL[point3d_idx],relCVPose,fx,fy,cx,cy,u1,v1,W,H});
                        corr_3d_2d_err += dist;''')
    edit('for(auto &x:SpecialPoints){','''for(auto &x:SpecialPoints){
                probe=x.first.c_str();
                capture=x.first=="x0";
                if(capture){anchors.clear();edges.clear();motions.clear();}''')
    edit('    // auto logger =',r'''
    if(verborse && probe){
        if(anchors.empty() || edges.empty() || motions.empty())
            throw std::runtime_error("No frozen observations");
        double ca=0,cb=0,he=0;
        int outside=0,behind=0,overCA=0,overCB=0;
        const auto inv=Tcl.inverse();
        for(const auto& a:anchors){
            Eigen::Vector3d d=a.lidar-inv*a.camera;
            double r=a.plane?std::abs(d.dot(a.normal)):d.norm();
            ca+=r;
            overCA+=r>=iba_params.corr_3d_3d_threshold;
        }
        for(const auto& e:edges){
            Eigen::Vector3d p=e.relative.topLeftCorner(3,3)*(Tcl*e.lidar)+e.relative.topRightCorner(3,1);
            if(std::abs(p.z())<1e-10) throw std::runtime_error("Singular frozen projection");
            double u=e.fx*p.x()/p.z()+e.cx,v=e.fy*p.y()/p.z()+e.cy;
            outside+=(u<0 || u>=e.w || v<0 || v>=e.h);
            behind+=p.z()<=0;
            double r=std::hypot(u-e.u,v-e.v);
            cb+=r;
            overCB+=r>=iba_params.corr_3d_2d_threshold;
        }
        for(const auto& m:motions){
            Eigen::Matrix4d A=(Tcl*m.lidar).matrix(),B=m.camera*Tcl.matrix();
            auto a=SE3Log(A.topLeftCorner(3,3),A.topRightCorner(3,1));
            auto b=SE3Log(B.topLeftCorner(3,3),B.topRightCorner(3,1));
            he+=(a-b).norm();
        }
        ca/=anchors.size(); cb/=edges.size(); he/=motions.size();
        double total=iba_params.err_weight[0]*cb+iba_params.err_weight[1]*ca;
        std::printf("PAIR %s %.17g %.17g %.17g %.17g %.17g %.17g %.17g %zu %zu %zu %d %d %d %d\n",
            probe,corr_3d_3d_err,corr_3d_2d_err,Cval,ca,cb,he,total,
            anchors.size(),edges.size(),motions.size(),outside,behind,overCA,overCB);
    }
    // auto logger =''')
    edit('special_points.resize(1);','''special_points.resize(1);
        for(int div : {1,2,4,8})''')
    edit('sign*0.05;', 'sign*0.05/div;')
    edit('sign*0.0017453292519943296,','sign*0.0017453292519943296/div,')
    edit('"rz"}[axis],','"rz"}[axis]+"_"+std::to_string(div),')
    edit('if(runtime_config["audit_only"].as<bool>()){','''if(!runtime_config["audit_only"].as<bool>() || (arm!=2 && arm!=3))
        throw std::runtime_error("Only M2/M3 audit supported");
    if(runtime_config["audit_only"].as<bool>()){''')
    return s

if __name__=='__main__':
    p=Path('/opt/crossmodality/src/examples/iba_global.cpp')
    p.write_text(patch(p.read_text()))
