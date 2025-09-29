import numpy as np

class KernelPDESolver:
    def __init__(self, KTup, gamma, sub_size, X_size, r_func, p, f_func):
        """
        初始化核PDE求解器
        
        参数:
        KTup: 核函数参数
        gamma: 正则化参数
        sub_size: 子样本大小
        X_size: 总样本大小
        r_func: r函数，接受X并返回r值
        p: 常数参数
        f_func: f函数，接受X并返回f值
        """
        self.KTup = KTup
        self.gamma = gamma
        self.sub_size = sub_size
        self.X_size = X_size
        self.r_func = r_func
        self.p = p
        self.f_func = f_func
        
    def RBF_kernel(self, X, Y, sigma2):
        """RBF核函数"""
        X = np.array(X)
        Y = np.array(Y)
        mat1 = np.sum(X**2, 1).reshape(-1, 1)
        mat2 = np.sum(Y**2, 1)
        mat = mat1 + mat2 - 2 * np.dot(X, Y.T)
        mat = np.exp(-0.5 / sigma2 * mat)
        return mat
    
    def solve(self):
        """求解PDE"""
        # 生成训练数据
        X = np.linspace(0, 3, self.X_size)
        X_star = X.copy()
        X = X.reshape(-1, 1)
        
        # 从总样本中等间隔抽取子样本
        sorted_indices = np.linspace(0, self.X_size-1, self.sub_size, dtype=int)
        X_sub = X[sorted_indices]
        
        # 计算核矩阵
        K = self.RBF_kernel(X_sub, X_sub, self.KTup)
        
        # 核矩阵特征分解
        eigenvalue, featurevector = np.linalg.eig(K)
        A = eigenvalue
        B = featurevector
        
        # 训练集和支持向量生成的核矩阵
        KK = self.RBF_kernel(X, X_sub, self.KTup)
        K_1 = KK @ B
        A = np.sqrt(A)
        A = np.reciprocal(A)
        A = A * np.sqrt(self.sub_size)
        A1 = A.flatten()
        A_lam = np.diag(A1)
        
        F = K_1 @ A_lam
        X_F = F  # 训练集的特征函数
        
        X_F_1 = X_F[0, :].reshape(1, self.sub_size)
        
        # 重新组织X数据
        X = X_star.reshape(-1, 1)
        X = X[1:, :]
        KK = self.RBF_kernel(X, X_sub, self.KTup)
        
        # 计算导数相关的核矩阵
        X_diag = np.diag(X.flatten())
        X_sub_diag = np.diag(X_sub.flatten())
        KK_D = (KK @ X_sub_diag - X_diag @ KK) / self.KTup
        
        # 重新计算特征函数
        eigenvalue, featurevector = np.linalg.eig(K)
        A = eigenvalue
        B = featurevector
        K_1 = KK @ B
        A = np.sqrt(A)
        A = np.reciprocal(A)
        A = A * np.sqrt(self.sub_size)
        A1 = A.flatten()
        A_lam = np.diag(A1)
        
        F = K_1 @ A_lam
        X_F = F  # 训练集的特征函数
        
        # 计算导数特征函数
        eigenvalue, featurevector = np.linalg.eig(K)
        A = eigenvalue
        B = featurevector
        K_1 = KK_D @ B
        A = np.sqrt(A)
        A = np.reciprocal(A)
        A = A * np.sqrt(self.sub_size)
        A1 = A.flatten()
        A_lam = np.diag(A1)
        
        F_D = K_1 @ A_lam
        X_F_D = F_D  # 训练集的特征函数
        
        # 计算r和f值
        r = self.r_func(X)
        f = self.f_func(X)
        
        # 构建线性方程组
        E = np.eye(self.sub_size)
        zero = np.zeros((self.sub_size, 1))
        
        A_mat = (self.gamma * (f * X_F - X_F_D)).T
        B_mat = (self.gamma * f).T
        
        # 构建系数矩阵
        X11 = E + A_mat @ (f * X_F) - A_mat @ X_F_D - A_mat @ f @ X_F_1
        X12 = X_F_1.T
        X13 = zero
        X1 = np.hstack((X11, X12, X13))
        
        X21 = B_mat @ (f * X_F) - B_mat @ X_F_D - B_mat @ f @ X_F_1
        X22 = np.array([[1]])
        X23 = np.array([[0]])
        X2 = np.hstack((X21, X22, X23))
        
        X31 = X_F_1
        X32 = np.array([[0]])
        X33 = np.array([[1]])
        X3 = np.hstack((X31, X32, X33))
        
        X_solve = np.vstack((X1, X2, X3))
        
        # 构建右侧向量
        Y1 = -A_mat @ r - self.p * A_mat @ f
        Y2 = -B_mat @ r - self.p * B_mat @ f
        Y3 = np.array([[1]])
        
        Y_solve = np.vstack((Y1, Y2, Y3))
        
        # 求解线性方程组
        W_lam_b = np.linalg.solve(X_solve, Y_solve)
        
        # 预测
        X = X_star.reshape(-1, 1)
        KK = self.RBF_kernel(X, X_sub, self.KTup)
        
        X_diag = np.diag(X.flatten())
        X_sub_diag = np.diag(X_sub.flatten())
        KK_D = (X_diag @ KK - KK @ X_sub_diag) / self.KTup * -1
        
        eigenvalue, featurevector = np.linalg.eig(K)
        A = eigenvalue
        B = featurevector
        K_1 = KK @ B
        A = np.sqrt(A)
        A = np.reciprocal(A)
        A = A * np.sqrt(self.sub_size)
        A1 = A.flatten()
        A_lam = np.diag(A1)
        
        F = K_1 @ A_lam
        X_F = F  # 训练集的特征函数
        
        W = W_lam_b[:self.sub_size, :]
        b = W_lam_b[-1]
        y_p = np.real(np.dot(X_F, W) + b.item())
        
        return y_p