#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// Immutable COLMAP view/point adapter for the author's BAError.
struct ColmapPoint {
    cv::Mat xyz;
    cv::Mat GetWorldPos() const { return xyz; }
};
struct ColmapFrame {
    int mnId = -1;
    double fx,fy,cx,cy,mnMaxX,mnMaxY;
    cv::Mat tcw,twc;
    std::vector<cv::KeyPoint> mvKeysUn;
    std::unordered_map<ColmapPoint*,int> mmapMpt2Kpt;
    std::vector<std::pair<int,ColmapFrame*>> covis;
    cv::Mat GetPose() const { return tcw; }
    cv::Mat GetPoseSafe() const { return tcw; }
    cv::Mat GetPoseInverseSafe() const { return twc; }
    std::map<int,int> GetMatchedKptIds(const ColmapFrame* other) const {
        std::map<int,int> out;
        for (const auto& p:mmapMpt2Kpt) {
            auto it=other->mmapMpt2Kpt.find(p.first);
            if(it!=other->mmapMpt2Kpt.end()) out.emplace(p.second,it->second);
        }
        return out;
    }
    std::vector<ColmapFrame*> GetBestCovisibilityKeyFramesSafe(int n) const {
        std::vector<ColmapFrame*> out;
        for (const auto& p:covis) { if(int(out.size())>=n) break; out.push_back(p.second); }
        return out;
    }
    std::vector<ColmapFrame*> GetCovisiblesByWeightSafe(int w) const {
        std::vector<ColmapFrame*> out;
        for(const auto& p:covis) if(p.first>=w) out.push_back(p.second);
        return out;
    }
};
struct ColmapMap {
    std::vector<ColmapPoint> points;
    std::vector<ColmapFrame> frames;
    void load(const std::string& path,const std::vector<int>& ids,std::vector<ColmapFrame*>& out) {
        std::ifstream f(path);
        std::string magic; size_t np=0,nf=0;
        if(!(f>>magic>>np>>nf)||magic!="COLMAP_IBA_V1"||nf!=ids.size()||!np||!nf)
            throw std::runtime_error("Invalid COLMAP adapter header");
        points.resize(np); frames.resize(nf);
        std::vector<std::vector<int>> obs(np);
        for(auto& p:points) {
            double x,y,z; if(!(f>>x>>y>>z)) throw std::runtime_error("Invalid point");
            p.xyz=(cv::Mat_<double>(3,1)<<x,y,z);
        }
        for(size_t i=0;i<nf;++i) {
            auto& k=frames[i]; size_t nk=0;
            if(!(f>>k.mnId>>k.fx>>k.fy>>k.cx>>k.cy>>k.mnMaxX>>k.mnMaxY>>nk)||k.mnId!=ids[i])
                throw std::runtime_error("COLMAP frame order mismatch");
            k.tcw=cv::Mat::eye(4,4,CV_64F);
            for(int r=0;r<3;++r) for(int c=0;c<4;++c)
                if(!(f>>k.tcw.at<double>(r,c))) throw std::runtime_error("Invalid Tcw");
            k.twc=k.tcw.inv();
            k.mvKeysUn.reserve(nk);
            for(size_t j=0;j<nk;++j){
                double u,v; long long pid;
                if(!(f>>u>>v>>pid)||pid<-1||pid>=static_cast<long long>(np)) throw std::runtime_error("Invalid feature");
                k.mvKeysUn.emplace_back(float(u),float(v),1.f);
                if(pid>=0){
                    if(!k.mmapMpt2Kpt.emplace(&points[pid],int(j)).second) throw std::runtime_error("Duplicate point observation in image");
                    obs[pid].push_back(int(i));
                }
            }
            out.push_back(&k);
        }
        std::string extra; if(f>>extra) throw std::runtime_error("Unexpected trailing adapter data");
        std::vector<std::unordered_map<int,int>> weights(nf);
        for(const auto& track:obs)
            for(int i:track) for(int j:track) if(i!=j) ++weights[i][j];
        size_t no_covis=0;
        for(size_t i=0;i<nf;++i) {
            auto& k=frames[i];
            std::vector<std::pair<int,int>> ranked;
            for(const auto& p:weights[i]) ranked.emplace_back(p.second,p.first);
            std::sort(ranked.begin(),ranked.end(),[](const auto& a,const auto& b){return a.first!=b.first?a.first>b.first:a.second<b.second;});
            // ORB UpdateConnections uses >=15 shared points; fall back to best.
            for(const auto& p:ranked) if(p.first>=15||k.covis.empty()) k.covis.emplace_back(p.first,&frames[p.second]);
            if(k.covis.empty()) ++no_covis;
        }
        std::cout<<"COLMAP adapter: "<<np<<" points, "<<nf<<" views, "<<no_covis<<" views without covisibility"<<std::endl;
    }
};
