"""Create v2_markov_chains/Mô hình ngẫu nhiên.xlsx from the untouched ha1 template sheet
with 4 review sheets for the new A* Discrete-Time Markov Chain papers:
  - HittingTime  (Haris et al., NeurIPS 2025)
  - FairPageRank (Wang, Zhou & Gionis, WSDM 2026)
  - EvePPR       (Li, Fu & He, WWW 2023)
  - MDPMix       (Kausik, Tan & Tewari, ICML 2023 Short Oral)
"""

from __future__ import annotations

import math
import shutil
from copy import copy
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font


SRC_XLSX = Path("/home/khanhhk/VNPTAI/spa/v1_hmm_forecasting/Mô hình ngẫu nhiên.xlsx")
DST_XLSX = Path("/home/khanhhk/VNPTAI/spa/v2_markov_chains/Mô hình ngẫu nhiên.xlsx")


PAPERS = [
    {
        "sheet": "HittingTime",
        "b1": (
            "- Tên: Estimating Hitting Times Locally At Scale "
            "(Themistoklis Haris, Fabian Spaeh, Spyros Dragazis, Charalampos Tsourakakis — NeurIPS 2025, hạng A*, arXiv:2511.04343)\n"
            "- Keywords: Discrete-time Markov chains, hitting time, random walk, local algorithms, meeting time, coupling, effective resistance"
        ),
        "r3": (
            "- Bài toán: Ước lượng thời điểm chạm kỳ vọng h(u, v) — số bước trung bình để một du động ngẫu nhiên (random walk) xuất phát từ đỉnh u lần đầu chạm đỉnh đích v trên đồ thị vô hướng lớn.\n"
            "- Mục đích: Khắc phục chi phí toàn cục O(n^3) hoặc bộ nhớ lớn khi giải hệ phương trình ma trận cơ bản N = (I - Q)^{-1} bằng các thuật toán cục bộ chỉ cần truy vấn lân cận của đường đi ngẫu nhiên, đồng thời thiết lập cận dưới chặt về độ phức tạp mẫu."
        ),
        "r4": (
            "- Sơ đồ tổng quan: Khai thác biểu diễn thời điểm chạm qua phân phối dừng thuận nghịch pi_v = deg(v)/(2|E|) và hiệu số lần thăm đỉnh v của hai du động ngẫu nhiên xuất phát từ v và u; cắt ngắn tính toán ngay khi hai đường đi gặp nhau (meeting time / coupling — thuật toán local-delete).\n"
            "- Dữ liệu đầu vào: Đồ thị vô hướng liên thông G = (V, E) (danh sách cạnh/ma trận kề) và cặp đỉnh truy vấn (u, v); không cần đọc toàn bộ đồ thị vào bộ nhớ.\n"
            "- Thuật toán: exact / exact-sparse (giải hệ thưa (I - P_Q) t = 1), local-delete (ghép cặp & xóa cặp va chạm), cutoff (cắt bước độ dài L), sampling (Monte Carlo trực tiếp), cùng mở rộng cho điện trở hiệu dụng (effective resistance).\n"
            "- Độ đo đánh giá: Sai số tương đối trung bình (MRE) so với giá trị chính xác, tổng số bước đi ngẫu nhiên cần lấy mẫu (sample complexity) và thời gian chạy tường (ms)."
        ),
        "r5": (
            "- Dữ liệu thực nghiệm: Các mạng thực (karate-club 34 đỉnh, football 115 đỉnh, facebook-small 744 đỉnh, facebook 4.039 đỉnh / 88.234 cạnh, twitter) và đồ thị mô phỏng (Erdos-Renyi, Barabasi-Albert, Communities SBM).\n"
            "- Kết quả tái lập bằng mã nguồn Python chính thức (tkhar/hitting-time-at-scale): Kiểm chứng khớp ma trận cơ bản N = (I - Q)^{-1} tới 1,1e-13 (karate-club) và 2,8e-13 (football). Thuật toán local-delete đạt MRE 0,82% (football), 0,69% (facebook-small), 0,28% (communities-500) và 0,80% (facebook, h(u,v) trung bình 25.743 bước).\n"
            "- So sánh: Trên facebook, local-delete giảm sai số 7 lần so với cutoff (5,54%) và sampling (5,59%); trên communities-500 giảm 175,6 lần số bước lấy mẫu so với Monte Carlo (13.061 vs 2.294.137 bước)."
        ),
        "r6": (
            "- Tóm tắt: Đưa ra thuật toán cục bộ không chệch (dựa trên thời điểm gặp nhau) ước lượng chính xác thời điểm chạm trên đồ thị lớn mà không cần biết trước ngưỡng trộn toàn cục.\n"
            "- Ưu điểm: Đơn giản, không cần siêu tham số cắt bước nhạy cảm như cutoff, bám chặt lý thuyết phân phối dừng & ghép cặp xích Markov.\n"
            "- Nhược điểm: Chỉ áp dụng trực tiếp cho đồ thị vô hướng (xích Markov thuận nghịch có pi_v = deg(v)/(2|E|)); trên đồ thị có hướng chưa có công thức đối xứng tương đương."
        ),
        "r7": (
            "- Điểm mới: Kết nối chặt chẽ giữa ước lượng thời điểm chạm cục bộ, thời điểm gặp nhau của hai du động ngẫu nhiên (coupling trên đồ thị tích Kronecker) và kiểm định phân phối; chứng minh cả cận trên lẫn cận dưới tiệm cận chặt.\n"
            "- Hướng phát triển: Mở rộng sang đồ thị có hướng (không thuận nghịch), đồ thị có trọng số biến đổi theo thời gian, và dùng làm công cụ chẩn đoán khả năng tiếp cận liên nhóm trong các bài toán PageRank công bằng."
        ),
        "r8": (
            "- Điểm mạnh: Lý thuyết xác suất chặt chẽ (Markov Chain Chernoff bounds), mã nguồn Python/Numba gọn nhẹ, kết quả tái lập khớp rất sát bài báo gốc.\n"
            "- Điểm yếu: Chi phí bộ nhớ lưu trạng thái các hạt còn sống tăng theo số lượt walk R; hiệu quả giảm khi đồ thị có nút cổ chai cực hẹp khiến hai đường đi lâu gặp nhau."
        ),
    },
    {
        "sheet": "FairPageRank",
        "b1": (
            "- Tên: Fairness-aware PageRank via Edge Reweighting "
            "(Honglian Wang, Haoyun Zhou, Aristides Gionis — WSDM 2026, hạng A*, DOI: 10.1145/3773966.3777991)\n"
            "- Keywords: PageRank, stationary distribution, Markov chain, edge reweighting, group fairness, projected gradient descent, simplex projection"
        ),
        "r3": (
            "- Bài toán: Phân phối dừng PageRank chuẩn thường thiên lệch về nhóm đa số hoặc nhóm có cấu trúc liên kết đồng nhất cao (homophily), khiến nhóm thiểu số chịu thiệt về mức độ hiển thị.\n"
            "- Mục đích: Điều chỉnh trọng số xác suất chuyển trên các cạnh hiện có của ma trận chuyển P (không thêm/xóa cạnh và không sửa vector nhảy lại v) để tổng điểm PageRank của từng nhóm đạt phân phối mục tiêu phi với mức thay đổi trọng số nhỏ nhất."
        ),
        "r4": (
            "- Sơ đồ tổng quan: Xây dựng hai bài toán tối ưu phi lồi trên tập ma trận chuyển hợp lệ: phi-Fair PageRank (FairGD, vector nhảy lại đều) và Group-Adapted Fair PageRank (GroupAdaptGD, xét đồng thời K vector nhảy lại theo từng nhóm), dưới ràng buộc đơn hình C(P) hoặc ràng buộc hộp + đơn hình C'(P).\n"
            "- Dữ liệu đầu vào: Đồ thị có hướng/vô hướng G = (V, E) kèm nhãn nhóm đỉnh (nhị phân hoặc đa nhóm) và phân phối công bằng mục tiêu phi.\n"
            "- Thuật toán: Projected Gradient Descent (FairGD / GroupAdaptGD) dùng chuỗi Neumann tính ma trận nhạy cảm đối ngẫu Y_k = 1_k^T (I - (1-gamma) P^T)^{-1} và chiếu từng hàng ma trận chuyển lên đơn hình C(P) (Duchi) hoặc giao hộp-đơn hình C'(P) bằng Numba.\n"
            "- Độ đo đánh giá: Hàm mất mát công bằng MSE, độ lệch nhóm tối đa max_k |PR_k - phi_k|, độ dịch ma trận chuyển tương đối ||P_hat - P_0||_F / ||P_0||_F, tương quan thứ hạng Spearman và giá trị riêng thứ hai |lambda_2|."
        ),
        "r5": (
            "- Dữ liệu thực nghiệm: Các mạng thực có nhãn nhóm: books (105 đỉnh, 882 cạnh, 3 nhóm), blogs (1.224 đỉnh, 19.025 cạnh, 2 nhóm), mind (2.269 đỉnh, 11.345 cạnh, 2 nhóm) và soc-political-retweet (18.470 đỉnh, 48.365 cạnh, 2 nhóm).\n"
            "- Kết quả tái lập bằng mã nguồn Python chính thức (HongLWang/Fair-Pagerank-via-Edge-Rewighting, phi = 1/K): FairGD_C giảm loss xuống 4,68e-8 trên books (18 bước, gap 0,0003), 1,71e-5 trên blogs (3 bước, wshift 0,51%, Spearman 0,9972), 1,03e-6 trên mind (10 bước, wshift 4,60%, Spearman 1,0000); trên soc-political-retweet, FairGD_Cprime giảm loss 86,3% (7,90e-4, Spearman 0,893).\n"
            "- So sánh: Khớp hoàn toàn kết luận bài gốc — FairGD đạt công bằng gần tuyệt đối với biến động trọng số nhỏ hơn hẳn các baseline thêm cạnh/sửa nhảy lại (LFPR, FairWalk, CrossWalk), còn GroupAdaptGD tốn nhiều thay đổi trọng số hơn vì ràng buộc chặt hơn."
        ),
        "r6": (
            "- Tóm tắt: Cung cấp khung điều chỉnh trọng số cạnh trực tiếp trên ma trận chuyển Markov giúp kiểm soát phân phối dừng PageRank mà giữ nguyên tô-pô đồ thị gốc.\n"
            "- Ưu điểm: Bảo toàn cấu trúc liên kết (không tạo cạnh giả), đảm bảo tính hợp lệ ma trận chuyển P >= 0, P1 = 1 ở mọi bước lặp, hỗ trợ đa nhóm và ràng buộc biên C'(P).\n"
            "- Nhược điểm: Bài toán tối ưu phi lồi (nhạy với learning rate trên đồ thị lớn như retweet) và chỉ thiết kế cho đồ thị tĩnh — khi đồ thị thay đổi theo thời gian phải chạy lại từ đầu."
        ),
        "r7": (
            "- Điểm mới: Lần đầu tiên hệ thống hóa cả phi-Fair PageRank lẫn Group-Adapted Fair PageRank qua điều chỉnh trọng số cạnh kèm thuật toán chiếu hộp-đơn hình chính xác O(d log d).\n"
            "- Hướng phát triển: Mở rộng sang đồ thị động (kết hợp cập nhật gia tăng EvePPR — chính là phương pháp Online Fair-EvePPR mà nhóm đề xuất) và bổ sung kiểm soát tốc độ trộn |lambda_2| cùng thời điểm chạm liên nhóm."
        ),
        "r8": (
            "- Điểm mạnh: Bám trực tiếp lý thuyết PageRank là phân phối dừng (Tuần 6), công thức gradient rõ ràng, mã nguồn Python công khai đầy đủ dữ liệu thực.\n"
            "- Điểm yếu: Chi phí lặp Power Iteration + chuỗi đối ngẫu từ đầu ở mỗi bước GD cao khi triển khai trực tuyến trên đồ thị biến đổi liên tục."
        ),
    },
    {
        "sheet": "EvePPR",
        "b1": (
            "- Tên: Everything Evolves in Personalized PageRank "
            "(Zihao Li, Dongqi Fu, Jingrui He — WWW 2023, hạng A*, DOI: 10.1145/3543507.3583474)\n"
            "- Keywords: Personalized PageRank, dynamic graphs, evolving Markov chain, offset propagation, Gauss-Southwell, power iteration, stationary distribution"
        ),
        "r3": (
            "- Bài toán: Theo dõi nhanh và chính xác vector phân phối dừng Personalized PageRank v^(t) = alpha P^(t) v^(t) + (1 - alpha) h^(t) khi đồng thời cả ma trận chuyển P^(t) (thêm/xóa cạnh) lẫn vector cá nhân hóa h^(t) đều biến đổi theo thời gian.\n"
            "- Mục đích: Tránh tính lại Power Iteration từ đầu ở mỗi mốc t, đồng thời đưa ra cận sai số lý thuyết chặt cho cả bản chính xác (EvePPR) lẫn bản xấp xỉ tăng tốc (EvePPR-APP)."
        ),
        "r4": (
            "- Sơ đồ tổng quan: Tách quá trình cập nhật tại mốc t thành hai bước tuyến tính: (1) Lan truyền độ lệch OSP (Offset Propagation) cập nhật ảnh hưởng của Delta P = P^(t) - P^(t-1) bằng chuỗi Neumann cắt ngưỡng ||x_offset||_1 <= eps; (2) Cập nhật ảnh hưởng của Delta h = h^(t) - h^(t-1) bằng theo dõi cơ sở one-hot (EvePPR) hoặc đẩy phần dư tọa độ Gauss-Southwell (EvePPR-APP).\n"
            "- Dữ liệu đầu vào: Chuỗi ma trận chuyển thưa theo thời gian P^(0), ..., P^(T) và chuỗi vector khởi phát h^(0), ..., h^(T) kèm hệ số tắt dần alpha = 0,85.\n"
            "- Thuật toán: Power Iteration chuẩn, OSP (Offset Propagation), EvePPR (OSP + theo dõi one-hot), EvePPR-APP (OSP + Gauss-Southwell).\n"
            "- Độ đo đánh giá: Sai số theo dõi chuẩn L1/L2 so với Power Iteration chính xác, phần dư phương trình điểm bất động ||v - alpha P v - (1-alpha) h||_1, thời gian chạy (ms) và hệ số tăng tốc."
        ),
        "r5": (
            "- Dữ liệu thực nghiệm: Mạng hỏi đáp động thực sx-mathoverflow (24.818 đỉnh, 506.550 cạnh, 5 mốc biến đổi liên tiếp mỗi 20.000 cạnh) cùng kịch bản đồ thị động tổng hợp Barabasi-Albert (1.000 đỉnh, 10 mốc).\n"
            "- Kết quả tái lập bằng mã nguồn Python chính thức (DongqiFu/EvePPR): Trên sx-mathoverflow (one-hot, 5 mốc), EvePPR đạt sai số L2 = 1,9e-5 (23,2 ms), EvePPR-APP đạt L2 = 2,1e-3 (14,0 ms) — chính xác hơn và nhanh hơn Hình 2 bài gốc (L2 ~ 2e-3 / 40 ms). Trên kịch bản vector h dày, OSP và EvePPR-APP tăng tốc 1,95x và 1,68x so với Power Iteration (7,0–8,1 ms vs 13,6 ms).\n"
            "- So sánh: Khớp hoàn toàn thứ tự độ chính xác EvePPR > EvePPR-APP > OSP và cận sai số lý thuyết Định lý 3.4 & 3.6 của bài báo."
        ),
        "r6": (
            "- Tóm tắt: Đề xuất khung cập nhật gia tăng gọn nhẹ cho Personalized PageRank trên đồ thị động toàn phần (cả P_t và h_t đều thay đổi) kèm chứng minh hội tụ và cận sai số rõ ràng.\n"
            "- Ưu điểm: Công thức chuỗi Neumann thuần đại số ma trận thưa, không cần giả thiết xích thuận nghịch, tái sử dụng triệt để phân phối dừng ở bước trước.\n"
            "- Nhược điểm: Không tích hợp kiểm soát công bằng nhóm (khi đồ thị lệch dần về nhóm đa số, EvePPR chỉ bám theo phân phối bị thiên lệch); vòng lặp Gauss-Southwell đơn đỉnh có overhead lớn trong Python thuần khi h_t thay đổi dày."
        ),
        "r7": (
            "- Điểm mới: Xử lý đồng thời biến động của cả ma trận chuyển P_t lẫn vector cá nhân hóa h_t trong một khung thống nhất có bảo đảm sai số L1 chặt.\n"
            "- Hướng phát triển: Mở rộng cơ chế OSP cho cả bài toán gốc lẫn bài toán đối ngẫu gradient để tăng tốc tối ưu hóa PageRank công bằng trên đồ thị động (Online Fair-EvePPR)."
        ),
        "r8": (
            "- Điểm mạnh: Ý tưởng toán học trực giác cao (từ chuỗi Neumann (I - alpha P)^{-1}), có sẵn PDF, slide, dữ liệu và mã nguồn Python gọn sạch.\n"
            "- Điểm yếu: Cần lưu trữ bộ đệm các vector cơ sở one-hot (hoặc chịu sai số cao hơn ở EvePPR-APP) khi vector h_t biến đổi trên nhiều đỉnh cùng lúc."
        ),
    },
    {
        "sheet": "MDPMix",
        "b1": (
            "- Tên: Learning Mixtures of Markov Chains and MDPs "
            "(Chinmaya Kausik, Kevin Tan, Ambuj Tewari — ICML 2023 Short Oral, hạng A*, PMLR 202, pp. 15970-16017, arXiv:2211.09403)\n"
            "- Keywords: Mixture of Markov chains, transition matrix estimation, subspace estimation, spectral clustering, expectation-maximization, mixing time"
        ),
        "r3": (
            "- Bài toán: Học đồng thời K ma trận chuyển ẩn P^(1), ..., P^(K) của một hỗn hợp các Xích Markov rời rạc (hoặc MDP) khi chỉ quan sát được tập các quỹ đạo ngắn, không có nhãn thành phần.\n"
            "- Mục đích: Vượt qua bẫy cực tiểu địa phương của thuật toán EM khởi tạo ngẫu nhiên và thiết lập thuật toán có bảo đảm lý thuyết với độ dài quỹ đạo chỉ cần cỡ thời gian trộn (mixing time) của xích."
        ),
        "r4": (
            "- Sơ đồ tổng quan: Gồm 3 bước: (1) Chia mỗi quỹ đạo thành hai cửa sổ cách nhau cỡ thời gian trộn để khử tương quan, ước lượng không gian con K chiều chứa các hàng ma trận chuyển (subspace.getEig); (2) Chiếu xác suất chuyển thực nghiệm lên không gian con K chiều, tính thống kê sai khác không chệch giữa mọi cặp quỹ đạo và gom cụm bằng Spectral Clustering; (3) Ước lượng P_hat^(k) cho từng cụm và tinh chỉnh bằng Hard/Soft-EM.\n"
            "- Dữ liệu đầu vào: Tập N quỹ đạo rời rạc độ dài H không gán nhãn sinh từ hỗn hợp K xích Markov trên S trạng thái.\n"
            "- Thuật toán: Subspace Spectral Clustering (ICML 2023), No-Subspace Clustering, Subspace-Initialized EM và Random-Initialized EM.\n"
            "- Độ đo đánh giá: Độ chính xác phân cụm quỹ đạo (sau ghép cặp hoán vị Hungarian), sai số Frobenius trung bình ||P_hat^(k) - P^(k)||_F, cùng thời gian trộn t_mix(0,25) và |lambda_2| của từng thành phần."
        ),
        "r5": (
            "- Dữ liệu thực nghiệm: Hai chế độ hỗn hợp Xích Markov thuần (nActions = 1) có kiểm soát chính xác mixing time: trộn nhanh (K=3, S=12, max t_mix=4) và trộn chậm (K=4, S=15, max t_mix=6), quét độ dài quỹ đạo H từ 20 đến 160 (5 lượt lặp/mốc).\n"
            "- Kết quả tái lập bằng mã nguồn Python chính thức (hetankevin/mdpmix): Ở chế độ trộn nhanh (H=40), Subspace + EM đạt 98,3% vs Random-Init EM 78,0% (+20,3 điểm %, đạt 100% và Frobenius 0,096 khi H >= 60). Ở chế độ trộn chậm (H=120), chiếu không gian con vượt không chiếu +33,4 điểm % (79,9% vs 46,5%), và Subspace + EM đạt 90,3% vs Random-Init EM 77,2%.\n"
            "- So sánh: Khớp chặt biên độ cải thiện (+20 đến +23 điểm %) so với EM ngẫu nhiên và xác nhận trực tiếp định lý tỉ lệ với mixing time trong bài báo gốc."
        ),
        "r6": (
            "- Tóm tắt: Đề xuất quy trình phổ + không gian con có bảo đảm lý thuyết để học hỗn hợp Xích Markov từ quỹ đạo ngắn, khắc phục triệt để điểm yếu nhạy khởi tạo của EM.\n"
            "- Ưu điểm: Lý thuyết sắc bén nối trực tiếp với thời gian trộn (Tuần 6), hiệu quả nổi bật khi không gian trạng thái lớn và trộn chậm, dùng làm bước khởi tạo cực tốt cho EM.\n"
            "- Nhược điểm: Cần biết trước số thành phần K và chọn ngưỡng cắt tau hợp lý cho đồ thị tương đồng (nhạy ngưỡng khi H quá nhỏ hơn t_mix)."
        ),
        "r7": (
            "- Điểm mới: Chứng minh ước lượng không gian con hạng K kết hợp thống kê chéo giữa hai nửa quỹ đạo độc lập tiệm cận cho phép phân tách hỗn hợp Xích Markov ở chế độ quỹ đạo ngắn (O(t_mix)).\n"
            "- Hướng phát triển: Tự động chọn K và ngưỡng phân cụm thích nghi, mở rộng sang hỗn hợp xích Markov không thuần nhất theo thời gian P_t^(k) và kết hợp học trực tuyến."
        ),
        "r8": (
            "- Điểm mạnh: Hội nghị ICML 2023 (Short Oral), cầu nối trực tiếp từ bài toán suy diễn ma trận chuyển P và mixing time (Tuần 1 & 6), mã nguồn Python/Numba dễ đọc và kiểm chứng nhanh.\n"
            "- Điểm yếu: Bản mã gốc có vài đoạn nhập TensorFlow không cần thiết cho chế độ NumPy và thiếu dữ liệu thô LastFM-1K tải ngoài; khi H quá ngắn so với t_mix, độ chính xác giảm nhanh."
        ),
    },
]


def _copy_cell_style(src, dst):
    if src.has_style:
        dst.font = copy(src.font)
        dst.fill = copy(src.fill)
        dst.border = copy(src.border)
        dst.alignment = copy(src.alignment)
        dst.number_format = src.number_format


def _estimate_height(text: str, col_chars: int = 92) -> float:
    if not text:
        return 24.0
    lines = 0
    for para in text.split("\n"):
        lines += max(1, math.ceil(len(para) / max(col_chars, 20)))
    return max(30.0, lines * 15.5 + 10.0)


def main():
    DST_XLSX.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC_XLSX, DST_XLSX)

    wb = openpyxl.load_workbook(DST_XLSX)
    # Remove old 4 paper sheets while keeping template sheet `ha1` 100% untouched
    for name in list(wb.sheetnames):
        if name != "ha1":
            del wb[name]

    tpl = wb["ha1"]

    for item in PAPERS:
        ws = wb.copy_worksheet(tpl)
        ws.title = item["sheet"]

        # Unmerge any accidental extra merges and keep ha1's exact B1:C1 merge structure
        # Check whether ha1 merges B1:C1 or puts text in B1
        ws["B1"].value = item["b1"]
        ws["C3"].value = item["r3"]
        ws["C4"].value = item["r4"]
        ws["C5"].value = item["r5"]
        ws["C6"].value = item["r6"]
        ws["C7"].value = item["r7"]
        ws["C8"].value = item["r8"]

        # Clean column widths and wrap text for crisp readability
        ws.column_dimensions["A"].width = 28
        ws.column_dimensions["B"].width = 36
        ws.column_dimensions["C"].width = 96

        for row_idx in range(1, 9):
            for col_idx in (1, 2, 3):
                cell = ws.cell(row_idx, col_idx)
                align = copy(cell.alignment) if cell.alignment else Alignment()
                align.wrap_text = True
                align.vertical = "top"
                cell.alignment = align
                if row_idx == 1 and col_idx == 2:
                    cell.font = Font(
                        name=cell.font.name if cell.font and cell.font.name else "Times New Roman",
                        size=11,
                        bold=True,
                    )

        ws.row_dimensions[1].height = _estimate_height(item["b1"], col_chars=115)
        for r_idx, key in [(3, "r3"), (4, "r4"), (5, "r5"), (6, "r6"), (7, "r7"), (8, "r8")]:
            ws.row_dimensions[r_idx].height = _estimate_height(item[key], col_chars=88)

        # Landscape, fit to 1 page wide
        ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
        ws.page_setup.paperSize = ws.PAPERSIZE_A4
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0

    wb.save(DST_XLSX)
    print("Created:", DST_XLSX, "| Sheets:", wb.sheetnames)


if __name__ == "__main__":
    main()
