# Docker 部署说明

## 📦 镜像信息

- **镜像名称**: ki-knowledge-graph
- **版本**: v1.0 / latest
- **基础系统**: Linux (Debian slim)
- **Python版本**: 3.10
- **端口**: 1010

## 🚀 快速开始

### 方法1: 使用 docker-compose（推荐）

1. **准备环境变量文件**

创建 `.env` 文件：
```bash
cat > .env << EOF
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-chat
EOF
```

2. **启动服务**

```bash
docker-compose up -d
```

3. **查看日志**

```bash
docker-compose logs -f
```

4. **停止服务**

```bash
docker-compose down
```

### 方法2: 使用 docker run

1. **创建数据目录**

```bash
mkdir -p data/storage data/uploads
```

2. **运行容器**

```bash
docker run -d \
  --name ki-knowledge-graph \
  -p 1010:1010 \
  -e OPENAI_API_KEY="your_openai_api_key_here" \
  -e OPENAI_BASE_URL="https://api.deepseek.com" \
  -e OPENAI_MODEL="deepseek-chat" \
  -v $(pwd)/data/storage:/data/storage \
  -v $(pwd)/data/uploads:/data/uploads \
  --restart unless-stopped \
  ki-knowledge-graph:latest
```

3. **查看日志**

```bash
docker logs -f ki-knowledge-graph
```

4. **停止容器**

```bash
docker stop ki-knowledge-graph
docker rm ki-knowledge-graph
```

## 🔧 从源码构建镜像

```bash
# 在项目根目录执行
docker build -t ki-knowledge-graph:latest .
```

## 📤 导出镜像为压缩包

### 导出镜像

```bash
docker save ki-knowledge-graph:latest | gzip > ki-knowledge-graph-v1.0.tar.gz
```

### 在其他机器上导入镜像

```bash
docker load < ki-knowledge-graph-v1.0.tar.gz
```

## 🌐 访问服务

服务启动后，访问：

- **Web界面**: http://localhost:1010
- **API文档**: http://localhost:1010/docs

## 📊 环境变量说明

| 变量名 | 说明 | 默认值 | 必填 |
|--------|------|--------|------|
| OPENAI_API_KEY | OpenAI API密钥 | - | ✅ 是 |
| OPENAI_BASE_URL | API基础URL | https://api.openai.com | ❌ 否 |
| OPENAI_MODEL | 模型名称 | gpt-3.5-turbo | ❌ 否 |
| STORAGE_DIR | 存储目录 | /data/storage | ❌ 否 |
| UPLOADS_DIR | 上传目录 | /data/uploads | ❌ 否 |

## 💾 数据持久化

容器内的数据目录：
- `/data/storage` - 生成的图谱文件
- `/data/uploads` - 上传的文档文件

**重要**: 请使用 `-v` 参数挂载外部目录以持久化数据！

## 🔍 健康检查

使用 docker-compose 时，系统会自动进行健康检查：
- 检查间隔: 30秒
- 超时时间: 10秒
- 重试次数: 3次
- 启动等待: 40秒

手动检查容器状态：
```bash
docker ps
docker inspect ki-knowledge-graph
```

## 🐛 故障排查

### 1. 容器无法启动

```bash
# 查看详细日志
docker logs ki-knowledge-graph

# 检查环境变量
docker inspect ki-knowledge-graph | grep -A 20 "Env"
```

### 2. API密钥错误

确保 `OPENAI_API_KEY` 环境变量正确设置：
```bash
docker exec ki-knowledge-graph env | grep OPENAI
```

### 3. 端口被占用

更改宿主机端口映射：
```bash
docker run -p 8080:1010 ...  # 使用8080端口代替1010
```

### 4. 数据丢失

确保数据目录正确挂载：
```bash
docker inspect ki-knowledge-graph | grep -A 10 "Mounts"
```

## 📝 示例：完整部署流程

```bash
# 1. 克隆或解压项目
cd /path/to/ki

# 2. 创建环境变量文件
cat > .env << EOF
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-chat
EOF

# 3. 创建数据目录
mkdir -p data/storage data/uploads

# 4. 启动服务
docker-compose up -d

# 5. 查看日志
docker-compose logs -f

# 6. 访问服务
# 浏览器打开: http://localhost:1010
```

## 🔄 更新镜像

```bash
# 1. 停止旧容器
docker-compose down

# 2. 拉取或加载新镜像
docker load < ki-knowledge-graph-v1.1.tar.gz

# 3. 启动新容器
docker-compose up -d
```

## 📋 生产环境建议

1. **使用固定版本标签**
   ```yaml
   image: ki-knowledge-graph:v1.0  # 而不是 :latest
   ```

2. **配置日志轮转**
   ```yaml
   logging:
     driver: "json-file"
     options:
       max-size: "10m"
       max-file: "3"
   ```

3. **设置资源限制**
   ```yaml
   deploy:
     resources:
       limits:
         cpus: '2'
         memory: 4G
       reservations:
         cpus: '1'
         memory: 2G
   ```

4. **使用反向代理**
   ```bash
   # Nginx 配置示例
   location /ki/ {
       proxy_pass http://localhost:1010/;
       proxy_set_header Host $host;
       proxy_set_header X-Real-IP $remote_addr;
   }
   ```

## 📞 技术支持

如遇问题，请检查：
1. Docker版本 >= 20.10
2. Docker Compose版本 >= 1.29
3. 系统内存 >= 2GB
4. 磁盘空间 >= 5GB

