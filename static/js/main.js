document.addEventListener('DOMContentLoaded', () => {
    const imageUpload = document.getElementById('imageUpload');
    const predictButton = document.getElementById('predictButton');
    const uploadedImage = document.getElementById('uploadedImage');
    const imagePreview = document.getElementById('imagePreview');
    const previewPlaceholder = document.getElementById('previewPlaceholder'); // Thêm placeholder
    const predictionResult = document.getElementById('predictionResult');
    const confidenceResult = document.getElementById('confidenceResult');
    const resultSection = document.getElementById('resultSection');
    const errorMessage = document.getElementById('errorMessage');

    let selectedFile = null;

    // Xử lý khi người dùng chọn file ảnh
    imageUpload.addEventListener('change', (event) => {
        selectedFile = event.target.files[0];
        if (selectedFile) {
            // Kiểm tra loại file
            if (!selectedFile.type.startsWith('image/')) {
                alert('Vui lòng chọn một file ảnh hợp lệ (JPG, PNG, GIF, v.v.).');
                imageUpload.value = ''; // Xóa file đã chọn
                selectedFile = null;
                return;
            }

            const reader = new FileReader();
            reader.onload = (e) => {
                uploadedImage.src = e.target.result;
                uploadedImage.style.display = 'block'; // Hiển thị ảnh
                imagePreview.style.border = 'none'; // Bỏ đường viền đứt nét sau khi có ảnh
                previewPlaceholder.style.display = 'none'; // Ẩn placeholder
            };
            reader.readAsDataURL(selectedFile);
            // Ẩn kết quả cũ và thông báo lỗi
            resultSection.style.display = 'none';
            errorMessage.style.display = 'none';
        } else {
            uploadedImage.style.display = 'none';
            imagePreview.style.border = '2px dashed #ddd'; // Hiện lại đường viền
            previewPlaceholder.style.display = 'block'; // Hiện lại placeholder
            selectedFile = null;
        }
    });

    // Xử lý khi người dùng nhấn nút "Phân tích ảnh"
    predictButton.addEventListener('click', async() => {
        if (!selectedFile) {
            alert('Vui lòng chọn một file ảnh để phân tích.');
            return;
        }

        // Ẩn kết quả cũ và thông báo lỗi
        resultSection.style.display = 'none';
        errorMessage.style.display = 'none';
        predictButton.textContent = 'Đang phân tích...';
        predictButton.disabled = true; // Vô hiệu hóa nút trong khi xử lý

        const formData = new FormData();
        formData.append('file', selectedFile);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (response.ok) {
                predictionResult.textContent = `Dự đoán: ${data.prediction}`;
                confidenceResult.textContent = `Độ tin cậy: ${data.confidence}`;
                resultSection.style.display = 'block'; // Hiển thị kết quả
            } else {
                errorMessage.querySelector('p').textContent = `Lỗi: ${data.error || 'Không xác định.'}`;
                errorMessage.style.display = 'block'; // Hiển thị lỗi
            }
        } catch (error) {
            console.error('Lỗi khi gửi yêu cầu:', error);
            errorMessage.querySelector('p').textContent = `Lỗi mạng hoặc server: ${error.message}`;
            errorMessage.style.display = 'block'; // Hiển thị lỗi
        } finally {
            predictButton.textContent = 'Phân tích ảnh';
            predictButton.disabled = false; // Kích hoạt lại nút
        }
    });
});