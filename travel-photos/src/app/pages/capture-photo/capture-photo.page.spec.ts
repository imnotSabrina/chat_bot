import { ComponentFixture, TestBed } from '@angular/core/testing';
import { CapturePhotoPage } from './capture-photo.page';

describe('CapturePhotoPage', () => {
  let component: CapturePhotoPage;
  let fixture: ComponentFixture<CapturePhotoPage>;

  beforeEach(() => {
    fixture = TestBed.createComponent(CapturePhotoPage);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });
});
