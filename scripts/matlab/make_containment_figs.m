% containment 비행의 논문용 3D 그림을 만든다. 열린 MATLAB 에서:
%     addpath <repo>/scripts/matlab; make_containment_figs
% 데이터: scripts/field/export_matlab.py 가 만든 <run>/matlab_data.mat. 출력: results/figs_matlab/ (PDF, PNG 300 dpi, FIG).
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
od = fullfile(root, 'results', 'figs_matlab'); if ~isfolder(od), mkdir(od); end
warning('off', 'MATLAB:print:ContentTypeImageSuggested');
runs = { % 데이터 폴더 (저장소 기준)                            이름               mode    snapshot 간격 s
    'results/swarm_isaac/atk1202/VC_gamma2',                 'VC_lqi_gamma2',   'all',  6
    'results/swarm_isaac/atk1202/VS_sine',                   'VS_lqi_sine',     'all',  6
    'results/swarm_isaac/atk1202/VC_gamma2',                 'VC_lqi_gamma2_laps', 'laps', 6
    'results/figs_matlab/ref_HC',                            'HC_reference',    'all',  6
    'results/figs_matlab/ref_HS',                            'HS_reference',    'all',  6
    'results/swarm_isaac/pretty1203b/helix2',                'pretty_helix2',   'all',  8.3   % 반 바퀴 간격이라 snapshot 이 위아래로 쌓인다
    'results/swarm_isaac/pretty1203b/helix3',                'pretty_helix3',   'all',  6.65
    'results/swarm_isaac/pretty1203b/square2',               'pretty_square2',  'all',  6
    'results/swarm_isaac/pretty1203b/eight',                 'pretty_eight',    'all',  5
    'results/swarm_isaac/pretty1203b/vortex',                'pretty_vortex',   'all',  6
    'results/figs_matlab/ref1203/helix2',                    'ref_helix2',      'all',  8.3
    'results/figs_matlab/ref1203/helix3',                    'ref_helix3',      'all',  6.65
};
for j = 1:size(runs, 1)
    f = fullfile(root, runs{j, 1}, 'matlab_data.mat');
    if ~isfile(f), fprintf('skip %s (no %s)\n', runs{j, 2}, f); continue; end
    fig_containment3d(f, fullfile(od, runs{j, 2}), runs{j, 3}, runs{j, 4});
end
