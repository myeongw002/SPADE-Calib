"""Build-time delta against the SPADE jammy-colmap image. Fail on source drift."""
from pathlib import Path


def replace(src, old, new, count=1):
    if src.count(old) != count:
        raise RuntimeError(f"Unexpected jammy-colmap source near {old!r}")
    return src.replace(old, new)


def patch_header(h):
    h = '#include <cmath>\n' + h
    h = replace(h, 'int mnId = -1;', '''int mnId = -1;
    int segment = -1;
    double metric = 0;''')
    h = replace(h, 'std::ifstream f(path);', '''std::ifstream f(path);
        std::ifstream table("/work/segments.txt");''')
    h = replace(h, 'k.tcw=cv::Mat::eye', '''int raw;
            if (!(table >> raw >> k.segment >> k.metric) || raw != k.mnId ||
                k.segment < -1 || !std::isfinite(k.metric) ||
                (k.segment < 0 ? k.metric != 0 : k.metric <= 0))
                throw std::runtime_error("Frame/segment/scale mismatch");
            k.tcw=cv::Mat::eye''')
    h = replace(h, 'if(f>>extra)', 'if((table>>extra) || (f>>extra))')
    # Filter before ranking, including the best-neighbor fallback.
    return replace(h, 'if(i!=j) ++weights[i][j];',
                   'if(i!=j && frames[i].segment>=0 && frames[i].segment==frames[j].segment) ++weights[i][j];')


def patch_cpp(s):
    def edit(old, new, count=1):
        nonlocal s
        s = replace(s, old, new, count)

    edit('int num_best_covis =', 'int dim = 6;\n    int num_best_covis =')
    edit('    double scale;\n    std::tie(rotation, translation, scale) = Sim3Exp<double>(xvec);',
         '''    double candidate;
    std::tie(rotation, translation, candidate) = Sim3Exp<double>(xvec);''')
    edit('TransformPointCloud(PL, PC, Tcl);', '''if (pKF->segment < 0) continue;
        const double scale = iba_params.dim == 7 ? candidate : pKF->metric;
        TransformPointCloud(PL, PC, Tcl);''')
    edit('if(Fi < KeyFrames.size() - 1)',
         'if(Fi + 1 < KeyFrames.size() && pKF->segment == KeyFrames[Fi+1]->segment)')
    edit('for(auto pKFConv:pCovisKFs)', '''if(iba_params.err_weight[0] == 0) continue;
        for(auto pKFConv:pCovisKFs)''')
    # Don't fabricate support for disabled losses. Preserve the upstream pooled means.
    start = s.index('        if(iba_params.err_weight[1] <= 1e-10)')
    stop = s.index('            for(auto const &[point2d_idx', start)
    s = s[:start] + '        if(iba_params.err_weight[1] > 0)\n        {\n' + s[stop:]
    for kind in ("3d_2d", "3d_3d"):
        edit(f'corr_{kind}_err /= valid_cnt_{kind};',
             f'corr_{kind}_err /= std::max(1, valid_cnt_{kind});')
    edit(' || edge_cnt==0)', ' || (iba_params->err_weight[0]>0 && edge_cnt==0))')
    edit('NOMAD::Double C3 = iba_params->valid_rate',
         'NOMAD::Double C3 = iba_params->err_weight[0]==0 ? -1.0 : iba_params->valid_rate')
    edit('    if(verborse)\n        std::printf("plane:', r'''    if(verborse)
        std::printf("SUPPORT CA=%d/%d CBA=%d/%d HE=%.0f\n",valid_cnt_3d_3d,cnt_3d_3d,
                    valid_cnt_3d_2d,cnt_3d_2d,Ccnt);
    if(verborse)
        std::printf("plane:''')
    edit('    iba_params.lb =', '''    const int arm = runtime_config["arm"].as<int>();
    if(arm<1 || arm>5 || iba_params.err_weight.size()!=2 ||
       !(iba_params.err_weight[0]>1e-10 && iba_params.err_weight[1]>1e-10))
        throw std::runtime_error("Expected M1-M5 and positive CBA/CA weights");
    if(arm==4) iba_params.err_weight[0]=0;
    if(arm==5) iba_params.err_weight[1]=0;
    const int dim = iba_params.dim = arm==1 ? 7 : 6;
    iba_params.lb =''')
    edit('const std::vector<double> init_frame_size', 'std::vector<double> init_frame_size')
    edit('std::vector<double> min_mesh_size(7, min_mesh);', '''if(init_frame_size.size()!=7 || iba_params.lb.size()!=7 || iba_params.ub.size()!=7)
        throw std::runtime_error("Expected original 7D settings");
    init_frame_size.resize(dim);
    std::vector<double> min_mesh_size(dim, min_mesh);''')
    edit('nomad_params->set_DIMENSION(7);', '''nomad_params->set_DIMENSION(dim);
    if(dim==7 && lb[6]<=0) throw std::runtime_error("Nonpositive search scale");
    x0.resize(dim); gtx0.resize(dim); lb.resize(dim); ub.resize(dim);''')
    # Special points retain all seven components. Fixed-scale runs ignore index 6.
    edit('double xvec[7];', 'double xvec[7] = {0,0,0,0,0,0,1};')
    edit('i < 7; ++i)\n            xvec', 'i < iba_params->dim; ++i)\n            xvec')
    edit('g2o::Vector7 res_log;\n    for(int i = 0; i < 7;', '''g2o::Vector7 res_log;
    res_log[6] = offset[6];
    for(int i = 0; i < dim;''')
    edit('    // Set NOMAD Parameters', '''    if(runtime_config["audit_only"].as<bool>()){
        special_points.resize(1);
        for(int axis=0;axis<6;++axis) for(int sign : {-1,1}){
            Eigen::Vector3d t=quat.translation();
            Eigen::Matrix3d R=quat.rotation().toRotationMatrix();
            if(axis<3) t[axis]+=sign*0.05;
            else R=Eigen::AngleAxisd(sign*0.0017453292519943296,
                        Eigen::Vector3d::Unit(axis-3)).toRotationMatrix()*R;
            g2o::Vector7 q=offset;
            q.head<6>()=g2o::SE3Quat(R,t).log();
            special_points.emplace_back(std::string(sign<0?"-":"+")+
                std::vector<std::string>{"tx","ty","tz","rx","ry","rz"}[axis],
                std::vector<double>(q.data(),q.data()+7));
        }
    }
    // Set NOMAD Parameters''')
    edit('                std::printf("Special Point', r'''                const double score = f1val*iba_params->err_weight[0]+f2val*iba_params->err_weight[1];
                const bool feasible = std::isfinite(score) && f1val<std::numeric_limits<double>::max()
                    && f2val<std::numeric_limits<double>::max() && Cval<=iba_params->he_threshold
                    && (iba_params->err_weight[0]==0 || (edge_cnt>0 &&
                       double(valid_edge_cnt)/(edge_cnt+1)>=iba_params->valid_rate));
                std::printf("MSCORE %s %.12g %d\n",x.first.c_str(),score,int(feasible));
                std::printf("Special Point''')
    return s


if __name__ == '__main__':
    root = Path('/opt/crossmodality')
    header = root/'include/colmap_iba_adapter.hpp'
    cpp = root/'src/examples/iba_global.cpp'
    h, s = patch_header(header.read_text()), patch_cpp(cpp.read_text())
    header.write_text(h)
    cpp.write_text(s)
